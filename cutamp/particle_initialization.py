# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import logging
from typing import Optional

import roma
import torch
from curobo.geom.types import Cuboid, Obstacle
from curobo.types.math import Pose

from jaxtyping import Float

from cutamp.config import TAMPConfiguration
from cutamp.costs import sphere_to_sphere_overlap
from cutamp.samplers import (
    grasp_4dof_sampler,
    grasp_6dof_sampler,
    place_4dof_sampler,
    sample_yaw,
)
from cutamp.tamp_domain import MoveFree, MoveHolding, Pick, Place, PlaceOnDynamicSurface, Push, PushStick
from cutamp.tamp_world import TAMPWorld
from cutamp.task_planning import PlanSkeleton
from cutamp.utils.common import (
    Particles,
    action_4dof_to_mat4x4,
    action_6dof_to_mat4x4,
    pose_list_to_mat4x4,
    sample_between_bounds,
    transform_spheres,
)
from cutamp.utils.shapes import MultiSphere

_log = logging.getLogger(__name__)


class ParticleInitializer:
    def __init__(self, world: TAMPWorld, config: TAMPConfiguration):
        if config.enable_traj:
            raise NotImplementedError("Trajectory initialization not yet supported")
        if config.place_dof != 4:
            raise NotImplementedError(f"Only 4-DOF grasp and placement supported for now, not {config.place_dof}")
        if config.grasp_dof != 4 and config.grasp_dof != 6:
            raise NotImplementedError(f"Only 4-DOF or 6-DOF grasp supported for now, not {config.grasp_dof}")
        self.world = world
        self.config = config
        self.q_init = world.q_init.repeat(config.num_particles, 1)

        # Sampler caching
        self.pick_cache = {}
        self.place_cache = {}
        self.push_button_cache = {}
        self.push_stick_cache = {}
        self.failed_push = set()

    def _find_surface_placement(self, surface: str, plan_skeleton: PlanSkeleton, current_idx: int) -> Optional[str]:
        """
        Find the placement parameter for a surface if it was placed earlier in the plan.
        This is used for block stacking where we need to sample relative to where a block was placed.

        Args:
            surface: The surface object name (e.g., "block0")
            plan_skeleton: The full plan skeleton
            current_idx: Current operator index (we only look at earlier operators)

        Returns:
            The placement parameter name if found, None otherwise
        """
        from cutamp.tamp_domain import Place, PlaceOnDynamicSurface

        # Look through earlier operators to see if this surface was placed
        for idx in range(current_idx):
            ground_op = plan_skeleton[idx]
            if ground_op.operator.name in (Place.name, PlaceOnDynamicSurface.name):
                obj, grasp, placement, _, q = ground_op.values
                # Check if the object being placed matches our surface
                if obj == surface:
                    return placement
        return None

    def _place_on_dynamic_surface(
        self,
        num_samples: int,
        obj: Obstacle,
        obj_spheres: Float[torch.Tensor, "n 4"],
        surface: Obstacle,
        surface_placements: Float[torch.Tensor, "num_samples 4"]
    ) -> Float[torch.Tensor, "num_samples 4"]:
        """
        Sample placement poses for an object on a dynamic surface (like block stacking).
        Instead of using the surface's initial pose, we use the sampled placement poses.

        Args:
            num_samples: Number of samples to generate
            obj: Object to place
            obj_spheres: Object collision spheres in local frame
            surface: Surface object (contains AABB info)
            surface_placements: Sampled placements of the surface [num_samples, 4] (x, y, z, yaw)

        Returns:
            Sampled placement poses in world frame [num_samples, 4]
        """
        # Determine the z-position of the min of the object spheres (in object frame)
        sph_bottom = obj_spheres[:, 2] - obj_spheres[:, 3]
        obj_bottom = sph_bottom.min()  # used as a delta
        obj_z_delta = -obj_bottom

        # Get surface AABB in its local frame
        if isinstance(surface, Cuboid):
            aabb_xy = surface.tensor_args.to_device(
                [[-surface.dims[0] / 2, -surface.dims[1] / 2], [surface.dims[0] / 2, surface.dims[1] / 2]]
            )
            surface_z = surface.dims[2] / 2
        else:
            raise NotImplementedError(f"Only Cuboid surfaces supported for dynamic placement, not {type(surface)}")

        # Sample XY positions within AABB in surface local frame
        xy = torch.rand(num_samples, 2, device=obj.tensor_args.device)
        xy = aabb_xy[0] + xy * (aabb_xy[1] - aabb_xy[0])

        # Sample z-offset
        z_lower, z_upper = 1e-3, 1e-2
        z = torch.rand(num_samples, 1, device=obj.tensor_args.device)
        z = z_lower + (z_upper - z_lower) * z
        z += obj_z_delta + surface_z

        # Combine xyz in surface local frame
        xyz_local = torch.cat([xy, z], dim=1)

        # Transform to world frame using surface placement poses
        surface_poses = action_4dof_to_mat4x4(surface_placements)  # [num_samples, 4, 4]

        # Transform local xyz to world frame
        xyz_local_hom = torch.cat([xyz_local, torch.ones(num_samples, 1, device=xyz_local.device)], dim=1)
        xyz_world_hom = torch.matmul(surface_poses, xyz_local_hom.unsqueeze(-1)).squeeze(-1)
        xyz_world = xyz_world_hom[:, :3]

        # Sample yaw
        yaw = sample_yaw(num_samples, None, obj.tensor_args.device)

        # Combine into 4-DOF placement
        place_4dof = torch.cat([xyz_world, yaw.unsqueeze(-1)], dim=1)
        return place_4dof

    def __call__(self, plan_skeleton: PlanSkeleton, verbose: bool = True) -> Optional[Particles]:
        config = self.config
        num_particles = self.config.num_particles
        world = self.world
        particles = {"q0": self.q_init.clone()}
        deferred_params = set()
        log_debug = _log.debug if verbose else lambda *args, **kwargs: None

        # Note: we don't consider state after executing earlier samples
        # Iterate through each ground operator in the plan skeleton and initialize and build up particles
        for idx, ground_op in enumerate(plan_skeleton):
            op_name = ground_op.operator.name
            params = ground_op.values
            header = f"{idx + 1}. {ground_op}"

            # MoveFree
            if op_name == MoveFree.name:
                q_start, _traj, q_end = params
                if q_start not in particles:
                    raise ValueError(f"{q_start=} should already be bound")
                deferred_params.add(q_end)
                log_debug(f"{header}. Deferred {q_end}")

            # MoveHolding
            elif op_name == MoveHolding.name:
                obj, grasp, q_start, _traj, q_end = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be bound")
                if q_start not in particles:
                    raise ValueError(f"{q_start=} should already be bound")
                deferred_params.add(q_end)
                log_debug(f"{header}. Deferred {q_end}")

            # Pick
            elif op_name == Pick.name:
                obj, grasp, q = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp in particles:
                    raise ValueError(f"{grasp=} shouldn't already be bound")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                # Note: pick cache currently assumes object is at same pose as when sampled
                if obj in self.pick_cache:
                    # important, we need to clone here
                    particles[grasp] = self.pick_cache[obj]["sampled_grasps"].clone()
                    ik_result = self.pick_cache[obj]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)
                    log_debug(
                        f"{header}. Using cached grasp poses for {obj}. {ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # Sample grasps
                obj_curobo = world.get_object(obj)
                obj_spheres = world.get_collision_spheres(obj)
                num_faces = 4 if isinstance(obj_curobo, Cuboid) else None

                # Sample 4 times as many grasps as particles
                if config.grasp_dof == 4:
                    sampled_grasps = grasp_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, num_faces=num_faces)
                    obj_from_grasp = action_4dof_to_mat4x4(sampled_grasps)
                else:
                    sampled_grasps = grasp_6dof_sampler(num_particles * 4, obj_curobo, num_faces=num_faces)
                    obj_from_grasp = action_6dof_to_mat4x4(sampled_grasps)

                # Select the grasps that are not in collision with the object
                grasp_spheres = transform_spheres(world.robot_container.gripper_spheres, obj_from_grasp)
                grasp_coll = sphere_to_sphere_overlap(obj_spheres, grasp_spheres)
                good_idxs = grasp_coll.topk(num_particles, largest=False).indices
                particles[grasp] = sampled_grasps[good_idxs]

                # Transform grasps to hand frame
                if config.random_init:
                    q_sample = sample_between_bounds(num_particles, world.robot_container.joint_limits)
                    particles[q] = q_sample
                else:
                    obj_from_grasp = obj_from_grasp[good_idxs]
                    world_from_obj = pose_list_to_mat4x4(obj_curobo.pose).to(world.tensor_args.device)
                    world_from_grasp = world_from_obj @ obj_from_grasp
                    world_from_ee = world_from_grasp @ world.tool_from_ee

                    # Solve IK with cuRobo
                    world_from_ee = Pose.from_matrix(world_from_ee)
                    ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding
                    log_debug(
                        f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                    )
                    particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Store in cache
                if config.cache_subgraphs:
                    self.pick_cache[obj] = {"sampled_grasps": particles[grasp], "ik_result": ik_result}

            # Place
            elif op_name == Place.name:
                obj, grasp, placement, surface, q = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be bound")
                if placement in particles:
                    raise ValueError(f"{placement=} shouldn't already be bound")
                if not world.has_object(surface):
                    raise ValueError(f"{surface=} not found in world")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                if (obj, surface) in self.place_cache:
                    # need to make sure the grasps match what is cached
                    actual_grasp = particles[grasp]
                    cached_grasp = self.place_cache[(obj, surface)]["grasp"]
                    if not (actual_grasp == cached_grasp).all():
                        raise RuntimeError(f"Grasps don't match for {obj} on {surface}")

                    # important, we need to clone here
                    sampled_placements = self.place_cache[(obj, surface)]["sampled_placements"].clone()
                    particles[placement] = sampled_placements
                    ik_result = self.place_cache[(obj, surface)]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)
                    log_debug(
                        f"{header}. Using cached placement poses for {obj}. {ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # Sample placements pose of object (in world frame)
                # Place operator is for STATIC surfaces only (e.g., table)
                obj_curobo = world.get_object(obj)
                obj_spheres = world.get_collision_spheres(obj)
                if config.random_init:
                    yaw = sample_yaw(num_particles * 4, None, self.world.tensor_args.device)
                    aabb = world.world_aabb.clone()
                    aabb[0, 2] = 0.0
                    aabb[1, 2] = max(aabb[1, 2], 0.2)
                    xyz = sample_between_bounds(num_particles * 4, aabb)
                    sampled_placements = torch.cat([xyz, yaw.unsqueeze(-1)], dim=1)
                else:
                    # Static surface - use initial pose from world
                    surface_curobo = world.get_object(surface)
                    sampled_placements = place_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, surface_curobo)

                # Select the placements that are not in collision with the object
                world_from_obj = action_4dof_to_mat4x4(sampled_placements)  # desired placement pose
                obj_place_spheres = transform_spheres(obj_spheres, world_from_obj)
                place_coll = world.collision_fn(obj_place_spheres[:, None].contiguous())[:, 0]
                best_idxs = place_coll.topk(num_particles, largest=False).indices
                sampled_placements = sampled_placements[best_idxs]
                world_from_obj = world_from_obj[best_idxs]

                # Set particles and then solve for robot configurations
                particles[placement] = sampled_placements
                if config.random_init:
                    q_sample = sample_between_bounds(num_particles, world.robot_container.joint_limits)
                    particles[q] = q_sample
                else:
                    # Get the hand pose given the placement pose in world frame.
                    # Need to take grasp into account to transform into hand frame.
                    if config.grasp_dof == 4:
                        obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
                    else:
                        obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
                    world_from_grasp = world_from_obj @ obj_from_grasp
                    world_from_ee = world_from_grasp @ world.tool_from_ee

                    # Solve IK
                    world_from_ee = Pose.from_matrix(world_from_ee)
                    ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding?
                    log_debug(
                        f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                    )
                    particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Store in cache
                if config.cache_subgraphs:
                    self.place_cache[(obj, surface)] = {
                        "sampled_placements": sampled_placements,
                        "ik_result": ik_result,
                        "grasp": particles[grasp],
                    }

            # PlaceOnDynamicSurface (for block stacking)
            elif op_name == PlaceOnDynamicSurface.name:
                obj, grasp, placement, obj2, q = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be bound")
                if placement in particles:
                    raise ValueError(f"{placement=} shouldn't already be bound")
                if not world.has_object(obj2):
                    raise ValueError(f"{obj2=} not found in world")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                # PlaceOnDynamicSurface is for DYNAMIC surfaces only (e.g., blocks on blocks)
                # We need to sample relative to where the surface block (obj2) was placed
                obj2_placement_param = self._find_surface_placement(obj2, plan_skeleton, idx)
                if not obj2_placement_param or obj2_placement_param not in particles:
                    raise ValueError(
                        f"PlaceOnDynamicSurface requires obj2 {obj2} to have been placed earlier, "
                        f"but couldn't find placement parameter"
                    )

                # Sample placements pose of object (in world frame)
                obj_curobo = world.get_object(obj)
                obj_spheres = world.get_collision_spheres(obj)
                obj2_curobo = world.get_object(obj2)

                if config.random_init:
                    # Random initialization: scatter blocks randomly in workspace (stress test mode)
                    yaw = sample_yaw(num_particles * 4, None, self.world.tensor_args.device)
                    aabb = world.world_aabb.clone()
                    aabb[0, 2] = 0.0
                    aabb[1, 2] = max(aabb[1, 2], 0.2)
                    xyz = sample_between_bounds(num_particles * 4, aabb)
                    sampled_placements = torch.cat([xyz, yaw.unsqueeze(-1)], dim=1)
                else:
                    # Normal mode: sample placements relative to the dynamic surface (block stacking)
                    # Get where obj2 (the surface) was actually placed
                    obj2_placements = particles[obj2_placement_param]  # [num_particles, 4]
                    log_debug(f"{header}. Object {obj2} (surface) is movable and placed at {obj2_placement_param}")

                    # Expand obj2 placements: repeat each placement 4 times to match sample count
                    # [num_particles, 4] -> [num_particles * 4, 4]
                    obj2_placements_expanded = obj2_placements.repeat_interleave(4, dim=0)

                    # Sample placements relative to each obj2 (surface) placement pose
                    sampled_placements = self._place_on_dynamic_surface(
                        num_particles * 4, obj_curobo, obj_spheres, obj2_curobo, obj2_placements_expanded
                    )

                # Select the placements that are not in collision with the object
                world_from_obj = action_4dof_to_mat4x4(sampled_placements)  # desired placement pose
                obj_place_spheres = transform_spheres(obj_spheres, world_from_obj)
                place_coll = world.collision_fn(obj_place_spheres[:, None].contiguous())[:, 0]
                best_idxs = place_coll.topk(num_particles, largest=False).indices
                sampled_placements = sampled_placements[best_idxs]
                world_from_obj = world_from_obj[best_idxs]

                # Set particles and solve for robot configurations
                particles[placement] = sampled_placements

                # Get the hand pose given the placement pose in world frame
                if config.grasp_dof == 4:
                    obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
                else:
                    obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
                world_from_grasp = world_from_obj @ obj_from_grasp
                world_from_ee = world_from_grasp @ world.tool_from_ee

                # Solve IK
                world_from_ee = Pose.from_matrix(world_from_ee)
                ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)
                log_debug(
                    f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                )
                particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

            # Push Button (without stick)
            elif op_name == Push.name:
                button, push_pose, q = params
                assert not config.random_init, "Random initialization not supported for pushing"
                if not world.has_object(button):
                    raise ValueError(f"{button=} not found in world")
                if push_pose in particles:
                    raise ValueError(f"{push_pose=} shouldn't already be bound")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                # Pruning failed subgraphs (i.e., we couldn't push this button at all)
                if button in self.failed_push and config.skip_failed_subgraphs:
                    return None

                if button in self.push_button_cache:
                    # important, we need to clone here
                    sampled_push = self.push_button_cache[button]["sampled_push"].clone()
                    particles[push_pose] = sampled_push
                    ik_result = self.push_button_cache[button]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)
                    log_debug(
                        f"{header}. Using cached push poses for {button}. {ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # Sample 4-DOF push poses for the button
                aabb = world.get_aabb(button).clone()
                surface_z = aabb[1, 2]  # top of the button aabb
                # add 1cm buffer
                lower_xy, upper_xy = aabb[:, :2]
                lower_xy += 0.01
                upper_xy -= 0.01

                sampled_xy = lower_xy + torch.rand(num_particles, 2, device=world.tensor_args.device) * (
                    upper_xy - lower_xy
                )
                sampled_z = (
                    surface_z.expand(num_particles) + 0.02 + world.collision_activation_distance
                )  # 2cm above button for now
                sampled_yaw = sample_yaw(num_particles, num_faces=None, device=world.tensor_args.device)
                sampled_push = torch.cat([sampled_xy, sampled_z[:, None], sampled_yaw[:, None]], dim=1)
                particles[push_pose] = sampled_push

                # Transform from tool to hand frame
                world_from_push = action_4dof_to_mat4x4(sampled_push)
                world_from_ee = world_from_push @ world.tool_from_ee

                # Solve IK with cuRobo
                world_from_ee = Pose.from_matrix(world_from_ee)
                ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding
                log_debug(
                    f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                )
                particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Failed subgraph!
                if not ik_result.success.any():
                    self.failed_push.add(button)

                # Cache the push poses
                if config.cache_subgraphs:
                    self.push_button_cache[button] = {"sampled_push": sampled_push, "ik_result": ik_result}

            # Push Button with Stick
            elif op_name == PushStick.name:
                button, stick_name, grasp, push_pose, q = params
                assert not config.random_init, "Random initialization not supported for pushing"
                if not world.has_object(button):
                    raise ValueError(f"{button=} not found in world")
                if not world.has_object(stick_name):
                    raise ValueError(f"{stick_name=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be binded")
                if push_pose in particles:
                    raise ValueError(f"{push_pose=} shouldn't already be binded")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be binded")

                if (button, stick_name) in self.push_stick_cache:
                    # need to make sure the grasps match what is cached
                    actual_grasp = particles[grasp]
                    cached_grasp = self.push_stick_cache[(button, stick_name)]["grasp"]
                    if not (actual_grasp == cached_grasp).all():
                        raise RuntimeError(f"Grasps don't match for {button} with {stick_name}")

                    # important, we need to clone here
                    sampled_push = self.push_stick_cache[(button, stick_name)]["sampled_push"].clone()
                    particles[push_pose] = sampled_push
                    ik_result = self.push_stick_cache[(button, stick_name)]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)

                    log_debug(
                        f"{header}. Using cached push for {button} with {stick_name}. "
                        f"{ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # Sample pushes for the button, this will be in the stick frame
                aabb = world.get_aabb(button).clone()
                surface_z = aabb[1, 2]  # top of the button aabb
                # add 1cm buffer
                lower_xy, upper_xy = aabb[:, :2]
                lower_xy += 0.01
                upper_xy -= 0.01

                sampled_xy = lower_xy + torch.rand(num_particles, 2, device=world.tensor_args.device) * (
                    upper_xy - lower_xy
                )
                sampled_z = (
                    surface_z.expand(num_particles) + 0.02 + world.collision_activation_distance
                )  # 2cm above button for now
                sampled_yaw = sample_yaw(num_particles, num_faces=None, device=world.tensor_args.device)
                sampled_push = torch.cat([sampled_xy, sampled_z[:, None], sampled_yaw[:, None]], dim=1)

                # Sample somewhere along the stick for the push
                stick: MultiSphere = world.get_object("stick")
                spheres = stick.spheres
                if not (spheres[:, 1:3] == 0.0).all():
                    raise ValueError("Expected stick spheres to have y and z positions of 0")
                sphere_x = spheres[:, 0]
                x_idxs = torch.randint(0, len(sphere_x), (num_particles,), device=spheres.device)
                sampled_x = sphere_x[x_idxs]

                stick_from_tip = torch.eye(4, device=world.tensor_args.device).repeat(num_particles, 1, 1)
                stick_from_tip[:, 0, 3] = -sampled_x

                # Where we are pushing the button with the stick - i.e., the pose of the stick
                world_from_push = action_4dof_to_mat4x4(sampled_push)
                world_from_stick = world_from_push @ stick_from_tip

                # Push pose is pose of stick in world frame
                rpy = roma.rotmat_to_euler("XYZ", world_from_stick[:, :3, :3])
                assert (rpy[:, :2] == 0.0).all(), "roll and pitch should be 0"
                pos = world_from_stick[:, :3, 3]
                yaw = rpy[:, 2]
                action_4dof = torch.cat([pos, yaw[:, None]], dim=1)
                particles[push_pose] = action_4dof

                # Convert to tool frame
                if config.grasp_dof == 4:
                    obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
                else:
                    obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
                world_from_grasp = world_from_stick @ obj_from_grasp
                world_from_ee = world_from_grasp @ world.tool_from_ee

                # Solve IK with cuRobo
                world_from_ee = Pose.from_matrix(world_from_ee)
                ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding
                log_debug(
                    f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                )
                particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Store in cache
                if config.cache_subgraphs:
                    self.push_stick_cache[(button, stick_name)] = {
                        "sampled_push": sampled_push,
                        "ik_result": ik_result,
                        "grasp": particles[grasp],
                    }

            # Unknown
            else:
                raise NotImplementedError(f"Unsupported operator {op_name}")

        # There should not be any deferred parameters left
        if deferred_params:
            raise RuntimeError(f"Deferred parameters not resolved: {deferred_params}")

        return particles
