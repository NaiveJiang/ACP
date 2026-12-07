#include "s17_motion.h"
#include "locomotion.h"

#include <GLFW/glfw3.h>

#include <chrono>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <memory>
#include <thread>

namespace s17
{
struct Options
{
    fs::path motion_dir = "../lafan1";
    fs::path scene = "../biped_s17/xml/scene.xml";
    fs::path motion_selection = default_motion_selection;
    fs::path prepared_motion;
    fs::path gamepad_db;
    double source_fps = 30;
    int headless_steps = 0;
};

void usage()
{
    std::cout << "Usage: ./controller [--motion-dir PATH] [--scene XML] [--motion-selection PATH] [--source-fps FPS] [--gamepad-db PATH] [--headless STEPS]\n"
              << "--prepared-motion PATH reads an ordered list of prepared 60 Hz CSV files\n"
              << "Gamepad: left X strafe / Y drive, right X body yaw / Y world yaw (2 rad/s max), RT + right stick orbit, A/Cross walk, LB/RB zoom\n"
              << "Keyboard: WASD move, Shift run, Space hold heading, Q/E turn, F1 trajectory, Esc quit\n";
}

Options parse_options(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string flag = argv[i];
        if (i + 1 == argc)
            throw std::runtime_error("Missing value for " + flag);
        const std::string value = argv[++i];
        if (flag == "--motion-dir")
            options.motion_dir = value;
        else if (flag == "--scene")
            options.scene = value;
        else if (flag == "--motion-selection")
            options.motion_selection = value;
        else if (flag == "--prepared-motion")
            options.prepared_motion = value;
        else if (flag == "--gamepad-db")
            options.gamepad_db = value;
        else if (flag == "--source-fps" || flag == "--headless")
        {
            size_t parsed = 0;
            if (flag == "--source-fps")
            {
                options.source_fps = std::stod(value, &parsed);
                if (!std::isfinite(options.source_fps) || options.source_fps < 1 || options.source_fps > 1000)
                    throw std::runtime_error("--source-fps must be between 1 and 1000");
            }
            else
            {
                options.headless_steps = std::stoi(value, &parsed);
                if (options.headless_steps <= 0)
                    throw std::runtime_error("--headless requires a positive step count");
            }
            if (parsed != value.size())
                throw std::runtime_error("Invalid value for " + flag);
        }
        else
            throw std::runtime_error("Unknown option " + flag);
    }
    return options;
}

quat local_chest_rotation(const Motion& motion, int frame)
{
    return quat_abs(quat_inv_mul(motion.matching.bone_rotations(frame, Entity),
                                match_rotation(motion.poses[frame])));
}

struct GamepadInput
{
    vec3 left_stick;
    vec3 right_stick;
    bool right_vertical_active;
    bool orbit;
    bool walk;
    int zoom;
};

struct TrajectoryPoint
{
    vec3 position;
    vec3 facing;
};

using Trajectory = std::array<TrajectoryPoint, 3>;

constexpr int search_interval = 6;
constexpr float simulation_halflife = 0.27f;
constexpr float blending_halflife = 0.10f;

vec3 gamepad_velocity(const GamepadInput& pad, quat facing, quat travel_heading, float walk);

struct Controller
{
    Motion& motion;
    int frame = 0;
    int search_countdown = search_interval;
    int force_search_countdown = search_interval;
    int turnaround_end = -1;
    int turn_landing = -1;
    float landing_yaw_rate = 0;
    int transitions = 0;
    int frames_since_transition = 2 * trajectory_horizon;
    bool follow_heading = false;
    bool world_yaw_held = false;

    vec3 simulation_position;
    vec3 simulation_velocity;
    vec3 simulation_acceleration;
    quat simulation_rotation;
    vec3 simulation_angular_velocity;
    vec3 desired_velocity;
    quat desired_heading;
    quat target_travel_heading;
    quat travel_heading;
    vec3 travel_angular_velocity;
    float velocity_change = 0;
    float rotation_change = 0;
    Trajectory trajectory{};

    vec3 position;
    vec3 velocity;
    quat rotation;
    vec3 angular_velocity;
    vec3 source_position;
    quat source_rotation;
    vec3 destination_position;
    quat destination_rotation;
    vec3 root_offset;
    vec3 root_offset_velocity;
    quat root_rotation_offset;
    vec3 root_rotation_offset_velocity;
    PoseVelocity offset{};
    PoseVelocity offset_velocity{};
    vec3 chest_offset;
    vec3 chest_offset_velocity;
    quat chest_rotation_offset;
    vec3 chest_rotation_offset_velocity;
    array1d<float> query;
    std::array<double,12> local_plan{};
    std::array<float,15> external_features{};
    bool external_query = false;

    explicit Controller(Motion& data)
        : motion(data), source_position(data.matching.bone_positions(0, Entity)),
          source_rotation(data.matching.bone_rotations(0, Entity)), query(data.matching.nfeatures())
    {}

    quat root_heading() const
    {
        return rotation;
    }

    void predict_trajectory(float yaw_rate, const GamepadInput* pad, float walk, float body_yaw_rate,
        const vec3* local_drive, bool turning_body_drive)
    {
        const float horizon_step = trajectory_stride * dt;
        vec3 predicted_position = simulation_position;
        vec3 predicted_velocity = simulation_velocity;
        vec3 predicted_acceleration = simulation_acceleration;
        quat heading_goal = desired_heading;
        quat travel_goal = target_travel_heading;
        quat future_rotation = simulation_rotation;
        quat future_travel = travel_heading;
        vec3 future_angular_velocity = simulation_angular_velocity;
        vec3 future_travel_velocity = travel_angular_velocity;
        const vec3 initial_local = quat_inv_mul_vec3(simulation_rotation, desired_velocity);
        const quat turn_step = quat_from_angle_axis(yaw_rate * dt, up());
        const quat travel_step = quat_from_angle_axis(body_yaw_rate * dt, up());
        for (size_t i = 0; i < trajectory.size(); ++i)
        {
            if (pad || yaw_rate != 0.0f)
            {
                for (int j = 0; j < trajectory_stride; ++j)
                {
                    heading_goal = quat_mul(heading_goal, turn_step);
                    const quat previous_rotation = future_rotation;
                    simulation_rotations_update(future_rotation, future_angular_velocity,
                        heading_goal, simulation_halflife, dt);
                    if (turning_body_drive)
                    {
                        const quat delta = quat_mul_inv(future_rotation, previous_rotation);
                        predicted_velocity = quat_mul_vec3(delta, predicted_velocity);
                        predicted_acceleration = quat_mul_vec3(delta, predicted_acceleration);
                        simulation_positions_integrate(predicted_position, predicted_velocity, predicted_acceleration,
                            quat_mul_vec3(future_rotation, initial_local), simulation_halflife, dt);
                    }
                    if (pad)
                    {
                        travel_goal = quat_mul(travel_goal, travel_step);
                        simulation_rotations_update(future_travel, future_travel_velocity,
                            travel_goal, simulation_halflife, dt);
                    }
                }
            }
            else
            {
                future_rotation = simulation_rotation;
                future_angular_velocity = simulation_angular_velocity;
                simulation_rotations_update(future_rotation, future_angular_velocity,
                    heading_goal, simulation_halflife, (i + 1) * horizon_step);
            }

            vec3 future_velocity = pad
                ? gamepad_velocity(*pad, future_rotation, future_travel, walk) : desired_velocity;
            if (local_drive)
                future_velocity = quat_mul_vec3(future_rotation, *local_drive);
            trajectory[i].facing = quat_mul_vec3(future_rotation, vec3(0, 0, 1));
            if (!turning_body_drive)
                simulation_positions_integrate(predicted_position, predicted_velocity, predicted_acceleration,
                    future_velocity, simulation_halflife, horizon_step);
            trajectory[i].position = predicted_position;
        }
    }

    Trajectory matched_trajectory()
    {
        auto& db = motion.matching;
        const quat alignment = quat_mul_inv(root_heading(), db.bone_rotations(frame, Entity));
        Trajectory matched;
        for (size_t i = 0; i < matched.size(); ++i)
        {
            const int future = database_trajectory_index_clamp(db, frame, (i + 1) * trajectory_stride);
            matched[i] = {
                position + quat_mul_vec3(alignment, db.bone_positions(future, Entity) - db.bone_positions(frame, Entity)),
                quat_mul_vec3(quat_mul(alignment, db.bone_rotations(future, Entity)), vec3(0, 0, 1))
            };
        }
        return matched;
    }

    void transition_to(int match)
    {
        auto& db = motion.matching;
        source_position = db.bone_positions(match, Entity);
        source_rotation = db.bone_rotations(match, Entity);
        destination_position = position;
        destination_rotation = rotation;

        const quat alignment = quat_mul_inv(destination_rotation, source_rotation);
        inertialize_transition(root_offset, root_offset_velocity, position, velocity, position,
            quat_mul_vec3(alignment, db.bone_velocities(match, Entity)));
        inertialize_transition(root_rotation_offset, root_rotation_offset_velocity,
            rotation, angular_velocity, rotation,
            quat_mul_vec3(alignment, db.bone_angular_velocities(match, Entity)));

        for (int i = 2; i < pose_size; ++i)
        {
            if (i >= 3 && i < 7)
                continue;
            offset[i] += motion.poses[frame][i] - motion.poses[match][i];
            offset_velocity[i] += motion.velocities[frame][i] - motion.velocities[match][i];
        }
        inertialize_transition(chest_offset, chest_offset_velocity,
            db.bone_positions(frame, Chest), db.bone_velocities(frame, Chest),
            db.bone_positions(match, Chest), db.bone_velocities(match, Chest));
        inertialize_transition(chest_rotation_offset, chest_rotation_offset_velocity,
            local_chest_rotation(motion, frame), vec3(), local_chest_rotation(motion, match), vec3());
        frame = match;
        frames_since_transition = 0;
        ++transitions;
    }

    void start_turnaround(float angle, quat target, float exit_speed)
    {
        const auto& db = motion.matching;
        const vec3 exit = quat_inv_mul_vec3(rotation, quat_mul_vec3(target, vec3(0, 0, 1)));
        const vec3 entry = quat_inv_mul_vec3(rotation, simulation_velocity);
        const bool reversal = std::abs(angle) >= .78f * PIf;
        if (entry.z < (reversal ? .65f : .30f))
            return;
        float best = FLT_MAX;
        const Turnaround* choice = nullptr;
        for (const auto& candidate : (reversal ? motion.turnarounds : motion.step_corners))
        {
            const float turn = std::copysign(1.f, angle) * candidate.yaw;
            const float travel = dot(candidate.exit_direction, exit);
            const float facing = dot(candidate.exit_facing, exit);
            if (turn <= 0 || (reversal ? (turn < .78f * PIf || turn > PIf + .02f)
                                       : std::abs(turn - std::abs(angle)) > .48f) || travel < .73f || facing < .73f)
                continue;
            float pose = 0;
            for (int j = 0; j < db.nfeatures() - 12; ++j)
                pose += squaref(db.features(frame, j) - db.features(candidate.start, j));
            const float cost = .12f * pose + 4.0f * squaref(length(candidate.entry_velocity - entry))
                + 5.f * (1.f - travel) + 3.5f * (1.f - facing) + 8.f * candidate.forward_excursion + 16.f * candidate.lateral_excursion
                + 2.f * squaref(candidate.exit_speed - exit_speed) + 1.2f * (candidate.end - candidate.start) * dt + 2.f * std::abs(std::abs(angle) - turn);
            if (cost < best) { best = cost; choice = &candidate; }
        }
        if (choice)
        {
            transition_to(choice->start);
            turnaround_end = choice->end;
            turn_landing = -1;
        }
    }

    void step(vec3 velocity_command, quat heading_command, float yaw_rate = 0.0f,
              const GamepadInput* pad = nullptr, float walk = 0.0f, float body_yaw_rate = 0.0f,
              const vec3* local_drive = nullptr, bool turning_body_drive = false, const vec3* stick_drive = nullptr)
    {
        auto& db = motion.matching;
        if (local_drive)
        {
            quat next_facing = simulation_rotation;
            vec3 next_angular_velocity = simulation_angular_velocity;
            simulation_rotations_update(next_facing, next_angular_velocity, heading_command, simulation_halflife, dt);
            velocity_command = quat_mul_vec3(next_facing, *local_drive);
        }
        const float next_velocity_change = length(velocity_command - desired_velocity) / dt;
        const float next_rotation_change =
            length(quat_differentiate_angular_velocity(heading_command, desired_heading, dt));
        const bool force_search = force_search_countdown <= 0 &&
            ((velocity_change >= 50.0f && next_velocity_change < 50.0f) ||
             (rotation_change >= 50.0f && next_rotation_change < 50.0f));
        if (force_search)
            force_search_countdown = search_interval;
        else if (force_search_countdown > 0)
            --force_search_countdown;
        desired_velocity = velocity_command;
        desired_heading = heading_command;
        follow_heading = pad != nullptr || local_drive != nullptr;
        if (follow_heading && body_yaw_rate != 0.0f)
            target_travel_heading = quat_normalize(quat_mul(target_travel_heading,
                quat_from_angle_axis(body_yaw_rate * dt, up())));
        velocity_change = next_velocity_change;
        rotation_change = next_rotation_change;
        predict_trajectory(yaw_rate, pad, walk, body_yaw_rate, local_drive, turning_body_drive);

        for (int k=0;k<3;++k) {
            const auto dp=quat_inv_mul_vec3(rotation,trajectory[k].position-position);
            const auto dr=quat_inv_mul_vec3(rotation,trajectory[k].facing);
            local_plan[2*k]=dp.z; local_plan[2*k+1]=dp.x;
            local_plan[6+2*k]=dr.z; local_plan[7+2*k]=dr.x;
        }
        frames_since_transition = std::min(frames_since_transition + 1, 2 * trajectory_horizon);
        const bool clip_ended = database_trajectory_index_clamp(db, frame, 1) == frame;
        const bool continuing_turn = std::abs(yaw_rate - landing_yaw_rate) < .20f &&
            yaw_rate * landing_yaw_rate > 0 && length(velocity_command) < .10f;
        if (!continuing_turn)
            turn_landing = -1;
        if (turnaround_end < 0 && (clip_ended || (frame >= turn_landing && (force_search || --search_countdown <= 0))))
        {
            const int pose_features = db.nfeatures() - 12;
            for (int i = 0; i < pose_features; ++i)
                query(i) = external_query ? external_features[i] : db.features(frame, i) * db.features_scale(i) + db.features_offset(i);
            for (size_t i = 0; i < trajectory.size(); ++i)
            {
                const vec3 local_pos = quat_inv_mul_vec3(rotation, trajectory[i].position - position);
                const vec3 local_dir = quat_inv_mul_vec3(rotation, trajectory[i].facing);
                query(pose_features + i * 2) = local_pos.x;
                query(pose_features + i * 2 + 1) = local_pos.z;
                query(pose_features + 6 + i * 2) = local_dir.x;
                query(pose_features + 6 + i * 2 + 1) = local_dir.z;
            }

            int match = (clip_ended || external_query) ? -1 : frame;
            float cost = FLT_MAX;
            const vec3 facing = quat_inv_mul_vec3(rotation, trajectory.back().facing);
            const float turn = std::abs(std::atan2(facing.x, facing.z));
            const float weight = std::clamp(turn, 0.0f, 1.0f)
                * std::max(0.0f, 1.0f - length(desired_velocity) / .20f);
            const bool settled = length(desired_velocity) < .001f && std::abs(yaw_rate) < .001f
                && length(simulation_velocity) < .08f && turn < .09f;
            const vec3 drive = quat_inv_mul_vec3(rotation, desired_velocity);
            // Classify robot-stick translation before pose blending can rotate its axes.
            const vec3 gait_drive = stick_drive ? *stick_drive : drive;
            const float side = std::abs(gait_drive.x);
            const bool diagonal = std::abs(gait_drive.z) > .4f * side;
            int group = diagonal ? (gait_drive.z > 0 ? 2 : 4) : 0;
            if (group == 0 || group == 2)
            {
                const int fast_group = group == 0 ? 8 : 6;
                const float engage_speed = group == 0 ? 1.12f : 1.65f;
                const auto& fast = motion.crossover_ranges[fast_group + int(gait_drive.x > 0)];
                const bool already_fast = std::any_of(fast.begin(), fast.end(),
                    [this](const auto& range) { return frame >= range.first && frame < range.second; });
                if (!fast.empty() && length(gait_drive) > engage_speed - (already_fast ? .20f : 0.f))
                    group = fast_group;
            }
            const auto& crossovers = motion.crossover_ranges[group + int(gait_drive.x > 0)];
            const bool in_crossover = std::any_of(crossovers.begin(), crossovers.end(),
                [this](const auto& range) { return frame >= range.first && frame < range.second; });
            // Allow small forward-stick corrections without switching gait. Release below
            // 25 degrees and engage above 35 to avoid chatter near the boundary.
            const float entry_ratio = gait_drive.z > 0.f
                ? (in_crossover ? .46631f : .70021f) : (in_crossover ? .18f : .25f);
            const bool lateral = side > .04f && side > entry_ratio * std::abs(gait_drive.z)
                && turn < .35f && std::abs(yaw_rate) < .25f;
            if (lateral && !crossovers.empty())
            {
                // Enter on a compatible pose and let the crossing and recovery steps finish.
                for (const auto& [start, end] : crossovers)
                {
                    if (!external_query && frame >= start && frame < end-1) { match = frame; break; }
                    for (int f = start; f < end-trajectory_horizon; ++f)
                    {
                        float distance = 0;
                        for (int j = 0; j < db.nfeatures(); ++j)
                        {
                            const float target = (query(j) - db.features_offset(j)) / db.features_scale(j);
                            distance += squaref(target - db.features(f,j));
                        }
                        if (distance < cost) { cost = distance; match = f; }
                    }
                }
            }
            else if (settled && !motion.idle_ranges.empty())
            {
                // Keep the rest motion continuous. On entry, match its nearest joint pose.
                match = -1;
                for (const auto& [start, end] : motion.idle_ranges)
                {
                    if (!external_query && frame >= start && frame < end-1) { match = frame; break; }
                    for (int f = start; f < end-search_interval; ++f)
                    {
                        float distance = 0;
                        for (int j = 7; j < pose_size; ++j)
                            distance += squaref(motion.poses[frame][j] + offset[j] - motion.poses[f][j]);
                        if (distance < cost) { cost = distance; match = f; }
                    }
                }
            }
            else if (weight > .05f)
            {
                // Give a newly selected step time to complete its weight transfer.
                const float blend_window = trajectory_horizon;
                const float recent = std::max(0.0f, 1.0f - frames_since_transition / blend_window);
                database_search(match, cost, db, query, weight * (1.0f + 40.0f * recent * recent),
                                20, 20, motion.turn_foot_cost.data(), weight);
            }
            else
            {
                const float straight_walk = std::clamp((drive.z-.45f)/.15f, 0.f, 1.f)
                    * std::clamp((1.35f-drive.z)/.25f, 0.f, 1.f)
                    * std::max(0.f, 1.f - std::abs(drive.x)/.15f)
                    * std::max(0.f, 1.f - std::max(turn, std::abs(yaw_rate))/.25f);
                database_search(match, cost, db, query, 0.f, 20, 20,
                                motion.narrow_walk_cost.data(), 4.f * straight_walk,
                                gait_drive.z > .04f && side <= entry_ratio * gait_drive.z
                                    ? motion.crossover_frame.data() : nullptr);
            }
            if (match >= 0 && match != frame)
            {
                transition_to(match);
                if (weight > .05f && yaw_rate != 0 && length(velocity_command) < .10f)
                {
                    turn_landing = motion.turn_landing[match];
                    landing_yaw_rate = yaw_rate;
                }
            }
            external_query = false;
            search_countdown = search_interval;
        }

        frame = database_trajectory_index_clamp(db, frame, 1);
        const quat alignment = quat_mul_inv(destination_rotation, source_rotation);
        inertialize_update(position, velocity, root_offset, root_offset_velocity,
            destination_position + quat_mul_vec3(alignment, db.bone_positions(frame, Entity) - source_position),
            quat_mul_vec3(alignment, db.bone_velocities(frame, Entity)), blending_halflife, dt);
        inertialize_update(rotation, angular_velocity, root_rotation_offset, root_rotation_offset_velocity,
            quat_normalize(quat_mul(alignment, db.bone_rotations(frame, Entity))),
            quat_mul_vec3(alignment, db.bone_angular_velocities(frame, Entity)), blending_halflife, dt);

        for (int i = 2; i < pose_size; ++i)
            decay_spring_damper_exact(offset[i], offset_velocity[i], blending_halflife, dt);
        decay_spring_damper_exact(chest_offset, chest_offset_velocity, blending_halflife, dt);
        decay_spring_damper_exact(chest_rotation_offset, chest_rotation_offset_velocity, blending_halflife, dt);

        if (turnaround_end >= 0)
        {
            simulation_position = position;
            simulation_velocity = velocity;
            simulation_acceleration = vec3();
            simulation_rotation = rotation;
            simulation_angular_velocity = angular_velocity;
            if (frame >= turnaround_end)
            {
                turnaround_end = -1;
                search_countdown = 0;
            }
            return;
        }
        const quat previous_rotation = simulation_rotation;
        simulation_rotations_update(simulation_rotation, simulation_angular_velocity,
            desired_heading, simulation_halflife, dt);
        if (turning_body_drive)
        {
            // Smooth drive speed in the rotating body frame, including during prediction.
            const quat delta = quat_mul_inv(simulation_rotation, previous_rotation);
            simulation_velocity = quat_mul_vec3(delta, simulation_velocity);
            simulation_acceleration = quat_mul_vec3(delta, simulation_acceleration);
        }
        simulation_positions_integrate(simulation_position, simulation_velocity, simulation_acceleration,
            desired_velocity, simulation_halflife, dt);
        if (follow_heading)
        {
            simulation_rotations_update(travel_heading, travel_angular_velocity,
                target_travel_heading, simulation_halflife, dt);
        }
        else
        {
            target_travel_heading = desired_heading;
            travel_heading = simulation_rotation;
            travel_angular_velocity = simulation_angular_velocity;
            world_yaw_held = false;
        }

        const vec3 adjusted_position = adjust_character_position_by_velocity(
            position, velocity, simulation_position, 0.5f, 0.1f, dt);
        const quat adjusted_rotation = follow_heading ? simulation_rotation : adjust_character_rotation_by_velocity(
            rotation, angular_velocity, simulation_rotation, 0.5f, 0.2f, dt);
        inertialize_root_adjust(root_offset, source_position, source_rotation,
            destination_position, destination_rotation, position, rotation,
            adjusted_position, adjusted_rotation);
        const vec3 clamped_position = clamp_character_position(position, simulation_position, 0.15f);
        const quat clamped_rotation = clamp_character_rotation(rotation, simulation_rotation, 0.5f * PIf);
        inertialize_root_adjust(root_offset, source_position, source_rotation,
            destination_position, destination_rotation, position, rotation,
            clamped_position, clamped_rotation);
    }

    void step(vec3 velocity_command, float yaw_rate, bool hold_heading)
    {
        quat heading_command = desired_heading;
        if (yaw_rate != 0)
            heading_command = quat_normalize(quat_mul(quat_from_angle_axis(yaw_rate * dt, up()), heading_command));
        else if (!hold_heading && length(velocity_command) > 0)
            heading_command = quat_from_angle_axis(std::atan2(velocity_command.x, velocity_command.z), up());
        step(velocity_command, heading_command, yaw_rate);
    }

    void write_pose(const mjModel* model, mjtNum* qpos) const
    {
        const Pose& pose = motion.poses[frame];
        quat chest_rotation = quat_mul(chest_rotation_offset, local_chest_rotation(motion, frame));
        if (follow_heading)
        {
            // Preserve the clip's lean without adding its chest yaw to the commanded heading.
            const vec3 forward = quat_mul_vec3(chest_rotation, vec3(0, 0, 1));
            const quat chest_yaw = quat_from_angle_axis(std::atan2(forward.x, forward.z), up());
            chest_rotation = quat_inv_mul(chest_yaw, chest_rotation);
        }
        const quat rotation = quat_mul(root_heading(), chest_rotation);
        const vec3 chest = position + quat_mul_vec3(root_heading(),
            motion.matching.bone_positions(frame, Chest) + chest_offset);
        qpos[0] = chest.z;
        qpos[1] = chest.x;
        qpos[2] = pose[2] + offset[2];
        qpos[3] = rotation.w;
        qpos[4] = rotation.z;
        qpos[5] = rotation.x;
        qpos[6] = rotation.y;
        mju_normalize4(qpos + 3);
        for (int joint = 1; joint < model->njnt; ++joint)
        {
            const int addr = model->jnt_qposadr[joint];
            mjtNum angle = pose[addr] + offset[addr];
            if (model->jnt_limited[joint])
                angle = std::clamp(angle, model->jnt_range[2 * joint], model->jnt_range[2 * joint + 1]);
            qpos[addr] = angle;
        }
    }

    void update_model(const mjModel* model, mjData* data) const
    {
        write_pose(model, data->qpos);
        mj_forward(model, data);
    }
};

void run_headless(Controller& controller, const mjModel* model, mjData* data, int steps)
{
    const std::array<vec3, 7> commands = {
        vec3(), vec3(0, 0, 0.9f), vec3(0.8f, 0, 0),
        vec3(-0.8f, 0, 0), vec3(0, 0, -0.8f), vec3(0, 0, 2.2f), vec3()
    };
    float distance = 0;
    for (int i = 0; i < steps; ++i)
    {
        const int phase = static_cast<int>(static_cast<long long>(i) * commands.size() / steps);
        const vec3 previous = controller.position;
        controller.step(commands[phase], 0, phase >= 2);
        controller.update_model(model, data);
        distance += length(controller.position - previous);
        if (!std::all_of(data->qpos, data->qpos + model->nq, [](mjtNum value) { return std::isfinite(value); }))
            throw std::runtime_error("Non-finite pose at step " + std::to_string(i));
    }
    std::cout << "Steps " << steps << " | transitions " << controller.transitions
              << " | distance " << distance << " m" << '\n';
}

vec3 read_stick(float x, float y)
{
    const vec3 stick(x, 0, y);
    const float magnitude = length(stick);
    if (magnitude <= 0.2f)
        return vec3();
    const float strength = std::min(magnitude, 1.0f);
    return stick * (strength * strength / magnitude);
}

GamepadInput decode_gamepad(const GLFWgamepadstate& state)
{
    const bool orbit = state.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER] > -0.15f;
    const float right_x = state.axes[GLFW_GAMEPAD_AXIS_RIGHT_X];
    const float right_y = state.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y];
    const vec3 right_vertical = -read_stick(0.0f, right_y);
    const vec3 right_stick = orbit ? read_stick(right_x, right_y)
        : right_vertical - read_stick(right_x, 0.0f);
    const float left_x = state.axes[GLFW_GAMEPAD_AXIS_LEFT_X];
    const float left_y = state.axes[GLFW_GAMEPAD_AXIS_LEFT_Y];
    return {
        -read_stick(left_x, 0.0f) - read_stick(0.0f, left_y),
        right_stick,
        right_vertical.z != 0.0f,
        orbit,
        state.buttons[GLFW_GAMEPAD_BUTTON_A] == GLFW_PRESS,
        (state.buttons[GLFW_GAMEPAD_BUTTON_LEFT_BUMPER] == GLFW_PRESS) -
            (state.buttons[GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER] == GLFW_PRESS)
    };
}

vec3 gamepad_velocity(const GamepadInput& pad, quat facing, quat travel_heading, float walk)
{
    const float forward_speed = lerpf(2.2f, 0.9f, walk);
    const float side_speed = lerpf(1.15f, 0.75f, walk);
    const vec3 forward = quat_mul_vec3(travel_heading, vec3(0, 0, forward_speed * pad.left_stick.z));
    const vec3 sideways = quat_mul_vec3(facing, vec3(side_speed * pad.left_stick.x, 0, 0));
    const float stick_scale = std::max(1.0f, std::abs(pad.left_stick.x) + std::abs(pad.left_stick.z));
    return (forward + sideways) / stick_scale;
}

void step_gamepad(Controller& controller, const GamepadInput& pad, float walk)
{
    constexpr float max_yaw_rate = 2.0f;
    const float body_turn = pad.orbit ? 0.0f : pad.right_stick.x;
    const float world_turn = pad.orbit ? 0.0f : pad.right_stick.z;
    if (controller.world_yaw_held && !pad.right_vertical_active)
    {
        // Rejoin the body's heading and its remaining angular motion on stick release.
        controller.target_travel_heading = controller.desired_heading;
        controller.travel_heading = controller.simulation_rotation;
        controller.travel_angular_velocity = controller.simulation_angular_velocity;
        controller.world_yaw_held = false;
    }
    if (world_turn != 0.0f)
        controller.world_yaw_held = true;

    // Limit total yaw without letting world yaw change the local rate that steers travel.
    const float body_yaw_rate = max_yaw_rate * body_turn;
    const float yaw_rate = clampf(body_yaw_rate + max_yaw_rate * world_turn, -max_yaw_rate, max_yaw_rate);
    const float world_yaw_rate = yaw_rate - body_yaw_rate;
    const quat body_step = quat_from_angle_axis(body_yaw_rate * dt, up());
    const quat world_step = quat_from_angle_axis(world_yaw_rate * dt, up());
    const quat goal = quat_mul(world_step, quat_mul(controller.desired_heading, body_step));
    controller.step(gamepad_velocity(pad, controller.root_heading(), controller.travel_heading, walk),
        quat_normalize(goal), yaw_rate, &pad, walk, body_yaw_rate);
}

void load_gamepad_mappings(const fs::path& path)
{
    // BEITONG A1N2 BFM in USB HID mode (20bc:505c). Linux orders GAS before BRAKE.
    constexpr char beitong_a1n2[] =
        "03000000bc2000005c50000011010000,BEITONG A1N2 BFM,"
        "a:b0,b:b1,x:b3,y:b4,back:b10,start:b11,guide:b12,leftstick:b13,rightstick:b14,"
        "leftshoulder:b6,rightshoulder:b7,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,"
        "leftx:a0,lefty:a1,rightx:a2,righty:a3,lefttrigger:a5,righttrigger:a4,platform:Linux,";
    if (!glfwUpdateGamepadMappings(beitong_a1n2))
        throw std::runtime_error("Cannot register the BEITONG A1N2 BFM gamepad mapping");

    if (path.empty())
        return;
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot read gamepad mappings " + path.string());
    const std::string mappings((std::istreambuf_iterator<char>(file)), {});
    if (mappings.empty() || !glfwUpdateGamepadMappings(mappings.c_str()))
        throw std::runtime_error("Invalid gamepad mappings " + path.string());
}

struct View
{
    mjvCamera camera;
    mjvOption options;
    mjvScene scene;
    mjrContext context;

    explicit View(const mjModel* model)
    {
        mjv_defaultCamera(&camera);
        mjv_defaultOption(&options);
        mjv_defaultScene(&scene);
        mjr_defaultContext(&context);
        options.geomgroup[3] = 0;
        camera.distance = 3.2;
        camera.azimuth = -25;
        camera.elevation = -19;
        mjv_makeScene(model, &scene, 2000);
        mjr_makeContext(model, &context, mjFONTSCALE_100);
    }

    ~View()
    {
        mjr_freeContext(&context);
        mjv_freeScene(&scene);
    }

    void draw_trajectory(vec3 origin, const Trajectory& trajectory, float height, const float color[4])
    {
        origin.y = height;
        vec3 previous = origin;
        const auto connector = [&](int type, float width, vec3 start, vec3 finish) {
            if (scene.ngeom >= scene.maxgeom || length(finish - start) < 1e-4f)
                return;
            const mjtNum from[] = {start.z, start.x, start.y};
            const mjtNum to[] = {finish.z, finish.x, finish.y};
            mjvGeom* geom = &scene.geoms[scene.ngeom++];
            mjv_initGeom(geom, type, nullptr, nullptr, nullptr, color);
            mjv_connector(geom, type, width, from, to);
            geom->category = mjCAT_DECOR;
        };
        for (const auto& point : trajectory)
        {
            const vec3 endpoint(point.position.x, height, point.position.z);
            connector(mjGEOM_LINE, 3.0f, previous, endpoint);
            connector(mjGEOM_ARROW, 0.012f, endpoint, endpoint + 0.13f * point.facing);
            previous = endpoint;
        }
    }

    void draw(const mjModel* model, mjData* data, mjrRect viewport, Controller* controller = nullptr)
    {
        camera.lookat[0] = data->qpos[0];
        camera.lookat[1] = data->qpos[1];
        camera.lookat[2] = 0.76;
        mjv_updateScene(model, data, &options, nullptr, &camera, mjCAT_ALL, &scene);
        if (controller)
        {
            const float orange[] = {1.0f, 0.47f, 0.12f, 1.0f};
            const float cyan[] = {0.1f, 0.8f, 0.92f, 1.0f};
            draw_trajectory(controller->position, controller->trajectory, 0.03f, orange);
            draw_trajectory(controller->position, controller->matched_trajectory(), 0.05f, cyan);
        }
        mjr_render(viewport, &scene, &context);
    }
};

void run_viewer(Controller& controller, const mjModel* model, mjData* data, const fs::path& gamepad_db)
{
    glfwSetErrorCallback([](int, const char* message) { std::cerr << "GLFW: " << message << '\n'; });
    if (!glfwInit())
        throw std::runtime_error("Cannot initialize the graphical viewer");
    struct GlfwSession { ~GlfwSession() { glfwTerminate(); } } glfw_session;
    load_gamepad_mappings(gamepad_db);
    const std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> window_owner(
        glfwCreateWindow(1280, 720, "Motion Matching - LAFAN1 / biped_s17", nullptr, nullptr), glfwDestroyWindow);
    GLFWwindow* window = window_owner.get();
    if (!window)
        throw std::runtime_error("Cannot open the S17 viewer");
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    {
        View view(model);
        using Clock = std::chrono::steady_clock;
        auto previous = Clock::now();
        double elapsed = dt;
        float walk_blend = 0;
        float walk_blend_velocity = 0;
        bool show_trajectory = true;
        bool toggle_was_down = false;
        const auto down = [window](int key) { return glfwGetKey(window, key) == GLFW_PRESS; };
        while (!glfwWindowShouldClose(window) && !down(GLFW_KEY_ESCAPE))
        {
            const auto now = Clock::now();
            elapsed = std::min(elapsed + std::chrono::duration<double>(now - previous).count(), 0.1);
            previous = now;
            const bool toggle_down = down(GLFW_KEY_F1);
            if (toggle_down && !toggle_was_down)
                show_trajectory = !show_trajectory;
            toggle_was_down = toggle_down;

            GLFWgamepadstate state{};
            int gamepad = -1;
            const char* unmapped_guid = nullptr;
            for (int id = GLFW_JOYSTICK_1; id <= GLFW_JOYSTICK_LAST; ++id)
            {
                if (glfwGetGamepadState(id, &state))
                {
                    gamepad = id;
                    break;
                }
                if (!unmapped_guid && glfwJoystickPresent(id))
                    unmapped_guid = glfwGetJoystickGUID(id);
            }
            const GamepadInput pad = gamepad >= 0 ? decode_gamepad(state) : GamepadInput{};
            const vec3 direction(down(GLFW_KEY_A) - down(GLFW_KEY_D), 0, down(GLFW_KEY_W) - down(GLFW_KEY_S));
            const float turn = 1.8f * (down(GLFW_KEY_Q) - down(GLFW_KEY_E));
            const float keyboard_speed = down(GLFW_KEY_LEFT_SHIFT) || down(GLFW_KEY_RIGHT_SHIFT) ? 2.2f : 0.9f;

            while (elapsed >= dt)
            {
                // MuJoCo stores the camera's look direction. The original azimuth locates the eye.
                const float azimuth = view.camera.azimuth * PIf / 180.0f + PIf;
                const float altitude = -view.camera.elevation * PIf / 180.0f;
                simple_spring_damper_exact(walk_blend, walk_blend_velocity, pad.walk ? 1.0f : 0.0f, 0.1f, dt);

                if (length(direction) > 0 || turn != 0 || down(GLFW_KEY_SPACE))
                {
                    const vec3 command = length(direction) > 0 ? keyboard_speed * normalize(direction) : vec3();
                    controller.step(command, turn, down(GLFW_KEY_SPACE));
                }
                else if (gamepad >= 0)
                {
                    step_gamepad(controller, pad, walk_blend);
                }
                else
                {
                    controller.step(vec3(), 0.0f, true);
                }

                if (pad.orbit)
                {
                    view.camera.azimuth = std::remainder(
                        (orbit_camera_update_azimuth(azimuth, pad.right_stick, false, dt) - PIf) * 180.0 / PIf,
                        360.0);
                    view.camera.elevation = -orbit_camera_update_altitude(
                        altitude, pad.right_stick, false, dt) * 180.0 / PIf;
                }
                view.camera.distance = std::clamp(view.camera.distance + 10.0 * pad.zoom * dt, 0.1, 100.0);
                elapsed -= dt;
            }
            controller.update_model(model, data);

            int width, height;
            glfwGetFramebufferSize(window, &width, &height);
            if (width > 0 && height > 0)
            {
                const mjrRect viewport{0, 0, width, height};
                view.draw(model, data, viewport, show_trajectory ? &controller : nullptr);
                const auto& db = controller.motion.matching;
                int clip = 0;
                while (controller.frame >= db.range_stops(clip))
                    ++clip;
                mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, "Source clip",
                    controller.motion.clips[clip].c_str(), &view.context);
                const char* input_name = gamepad >= 0 ? glfwGetGamepadName(gamepad) :
                    (unmapped_guid ? "Unmapped gamepad" : "Keyboard");
                const char* input_details = gamepad < 0 && unmapped_guid ? unmapped_guid : "";
                mjr_overlay(mjFONT_NORMAL, mjGRID_TOPRIGHT, viewport, input_name, input_details, &view.context);
                const char* controls = gamepad >= 0
                    ? "LS X strafe / Y drive   RS X body yaw / Y world yaw   RT + RS orbit"
                    : "WASD move   Shift run   Space hold heading   Q/E turn";
                mjr_overlay(mjFONT_NORMAL, mjGRID_BOTTOMLEFT, viewport, controls, "", &view.context);
                mjr_overlay(mjFONT_NORMAL, mjGRID_BOTTOMRIGHT, viewport, "F1: Trajectory",
                    show_trajectory ? "Orange: target   Cyan: match" : "Hidden", &view.context);
                glfwSwapBuffers(window);
            }
            glfwPollEvents();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}
}  // namespace s17

#ifdef S17_SEARCH_LIBRARY
namespace
{
struct SearchSession
{
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model{nullptr, mj_deleteModel};
    std::unique_ptr<mjData, decltype(&mj_deleteData)> data{nullptr, mj_deleteData};
    s17::Motion motion;
    std::unique_ptr<s17::Controller> controller;
    float walk = 0.0f;
    float walk_velocity = 0.0f;
    float yaw_rate = 0.0f;
    bool reversal_requested = false;
    float reversal_goal = 0;
    bool stick_heading = false;
    vec3 drive_at_heading;
};

void write_path(const s17::Trajectory& path, double* output)
{
    for (const auto& point : path)
    {
        *output++ = point.position.z;
        *output++ = point.position.x;
        *output++ = point.facing.z;
        *output++ = point.facing.x;
    }
}

void step_reference(s17::Controller& controller, float vx, float vy, float yaw_rate)
{
    const vec3 local(vy, 0.0f, vx);
    const quat step = quat_from_angle_axis(yaw_rate*s17::dt, s17::up());
    const quat goal = quat_normalize(quat_mul(step, controller.desired_heading));
    controller.step(vec3(), goal, yaw_rate, nullptr, 0.0f, 0.0f, &local);
}
}

extern "C" void* s17_search_create(const char* scene, const char* catalogue, int* frames,
    char* error, size_t error_size)
{
    try
    {
        auto session = std::make_unique<SearchSession>();
        session->model.reset(mj_loadXML(scene, nullptr, error, error_size));
        if (!session->model)
            return nullptr;
        session->data.reset(mj_makeData(session->model.get()));
        if (!session->data)
            throw std::runtime_error("Cannot allocate MuJoCo data");
        s17::load_motion(session->motion, {}, s17::match_fps, session->model.get(), session->data.get(), {}, catalogue);
        session->controller = std::make_unique<s17::Controller>(session->motion);
        *frames = session->motion.matching.nframes();
        return session.release();
    }
    catch (const std::exception& failure)
    {
        std::snprintf(error, error_size, "%s", failure.what());
        return nullptr;
    }
}

// Seed the next native search from two consecutive published student poses.
extern "C" void s17_search_anchor(void* handle, const double* prev, const double* now)
{
    using namespace s17;
    auto& session = *static_cast<SearchSession*>(handle);
    auto& motion = session.motion;
    session.controller = std::make_unique<Controller>(motion);
    auto& c = *session.controller;
    auto* m = session.model.get();
    auto* d = session.data.get();
    const int bodies[] = {body_id(m,"leg_l6_link"), body_id(m,"leg_r6_link"), body_id(m,"waist_yaw_link")};
    std::array<vec3,3> prior, current;
    for (int t=0; t<2; ++t) {
        std::copy_n(t ? now : prev, pose_size, d->qpos);
        mj_kinematics(m,d);
        for (int j=0; j<3; ++j)
            (t ? current : prior)[j] = match_position(d->xpos + 3*bodies[j]);
    }
    Pose pose;
    std::copy_n(now,pose_size,pose.begin());
    const quat full = match_rotation(pose);
    const vec3 ahead = quat_mul_vec3(full,vec3(0,0,1));
    const quat facing = quat_from_angle_axis(std::atan2(ahead.x,ahead.z),up());
    const vec3 root(now[1],0,now[0]);
    c.position = c.simulation_position = c.destination_position = root;
    c.rotation = c.destination_rotation = c.simulation_rotation = c.desired_heading = c.travel_heading = c.target_travel_heading = facing;
    c.velocity = c.simulation_velocity = vec3((now[1]-prev[1])/dt,0,(now[0]-prev[0])/dt);
    Pose prior_pose;
    std::copy_n(prev,pose_size,prior_pose.begin());
    const vec3 prior_ahead = quat_mul_vec3(match_rotation(prior_pose),vec3(0,0,1));
    c.angular_velocity = c.simulation_angular_velocity = up() * (std::remainder(std::atan2(ahead.x,ahead.z)-std::atan2(prior_ahead.x,prior_ahead.z),2.f*PIf)/dt);
    for (int j=0; j<5; ++j) {
        vec3 feature = j<2 ? current[j]-root : (current[j-2]-prior[j-2])/dt;
        feature = quat_inv_mul_vec3(facing,feature);
        c.external_features[3*j] = feature.x;
        c.external_features[3*j+1] = feature.y;
        c.external_features[3*j+2] = feature.z;
    }
    c.chest_offset = vec3()-motion.matching.bone_positions(0,Chest);
    c.chest_rotation_offset = quat_mul_inv(quat_inv_mul(facing,full),local_chest_rotation(motion,0));
    for (int i=2; i<pose_size; ++i) {
        if (i>=3 && i<7) continue;
        c.offset[i] = now[i]-motion.poses[0][i];
        c.offset_velocity[i] = (now[i]-prev[i])/dt-motion.velocities[0][i];
    }
    c.external_query = true;
    c.search_countdown = 0;
    session.reversal_requested = false;
}

extern "C" void s17_search_destroy(void* handle)
{
    delete static_cast<SearchSession*>(handle);
}

extern "C" void s17_search_gamepad(void* handle, const float* axes, int walk, int orbit,
    int hold_heading, float camera_yaw)
{
    auto& session = *static_cast<SearchSession*>(handle);
    session.controller->turnaround_end = -1;
    session.reversal_requested = false;
    GLFWgamepadstate input{};
    input.axes[GLFW_GAMEPAD_AXIS_LEFT_Y] = -axes[0];
    input.axes[GLFW_GAMEPAD_AXIS_LEFT_X] = -axes[1];
    input.axes[GLFW_GAMEPAD_AXIS_RIGHT_X] = -axes[2];
    input.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y] = -axes[3];
    input.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER] = orbit ? 1.0f : -1.0f;
    input.buttons[GLFW_GAMEPAD_BUTTON_A] = walk ? GLFW_PRESS : GLFW_RELEASE;
    const auto pad = s17::decode_gamepad(input);
    simple_spring_damper_exact(session.walk, session.walk_velocity, pad.walk ? 1.0f : 0.0f, 0.1f, s17::dt);
    const vec3 requested = s17::gamepad_velocity(pad, quat(), quat(), session.walk);
    session.yaw_rate = 0.0f;
    const float speed = length(requested);
    const vec3 drive = speed > 0.0f ? requested / speed : vec3();
    const vec3 aim(axes[2], 0.0f, axes[3]);
    quat goal = session.controller->desired_heading;
    if (!orbit && !hold_heading && length(aim) > 0.20f)
    {
        session.stick_heading = true;
        session.drive_at_heading = drive;
        const float heading = camera_yaw + std::atan2(aim.x, aim.z);
        goal = quat_from_angle_axis(heading, s17::up());
    }
    else if (!hold_heading && speed > 0.0f)
    {
        // A forward press uses the last aimed heading, even when aim was set at rest.
        const float same_direction = std::cos(PIf / 6.0f);
        if (session.stick_heading && drive.z >= same_direction)
            session.drive_at_heading = drive;
        else if (dot(drive, session.drive_at_heading) < same_direction)
            session.stick_heading = false;
        if (!session.stick_heading)
            goal = quat_from_angle_axis(std::atan2(drive.x, drive.z), s17::up());
    }
    const vec3 local_drive = hold_heading ? requested : vec3(0.0f, 0.0f, speed);
    session.controller->step(vec3(), goal, 0.0f, nullptr, 0.0f, 0.0f, &local_drive);
}

extern "C" void s17_search_velocity(void* handle, float vx, float vy, float wz, int hold_heading)
{
    auto& session = *static_cast<SearchSession*>(handle);
    session.controller->turnaround_end = -1;
    session.reversal_requested = false;
    session.yaw_rate = wz;
    session.controller->step(vec3(vy, 0, vx), wz, hold_heading != 0);
}

// Robot sticks specify translation in the body frame, even while yaw is changing.
static void body_step(s17::Controller& controller, bool& reversal_requested, float vx, float vy, float wz, float yaw)
{
    controller.turnaround_end = -1;
    reversal_requested = false;
    const vec3 world = quat_mul_vec3(quat_from_angle_axis(yaw, s17::up()), vec3(vy, 0, vx));
    const quat goal = quat_normalize(quat_mul(quat_from_angle_axis(wz * s17::dt, s17::up()), controller.desired_heading));
    const vec3 stick_drive(vy, 0, vx);
    controller.step(world, goal, wz, nullptr, 0.f, 0.f, nullptr, wz != 0 && (vx != 0 || vy != 0), &stick_drive);
}

static void heading_step(s17::Controller& controller, bool& reversal_requested, float& reversal_goal, float vx, float vy, float body_yaw, float remaining)
{
    const vec3 facing = quat_mul_vec3(controller.simulation_rotation, vec3(0, 0, 1));
    const float simulated = std::atan2(facing.x, facing.z);
    // Resolve an exact half-turn on the requested side of the quaternion antipode.
    const float delta = remaining + std::remainder(body_yaw - simulated, 2.0f * PIf);
    const float goal = simulated + std::clamp(delta, -PIf + 0.001f, PIf - 0.001f);
    const vec3 world = quat_mul_vec3(quat_from_angle_axis(body_yaw, s17::up()), vec3(vy, 0, vx));
    const float target = body_yaw + remaining;
    const bool forward = vx > .10f && std::abs(vy) < vx;
    const bool new_target = !reversal_requested ||
        std::abs(std::remainder(target - reversal_goal, 2.f * PIf)) > .05f;
    // A brief change of drive during the same heading request must not
    // interrupt an already selected pivot or restart it from a new phase.
    if (new_target)
        controller.turnaround_end = -1;
    if (forward && new_target && std::abs(remaining) >= .25f * PIf)
        controller.start_turnaround(remaining, quat_from_angle_axis(target, s17::up()), vx);
    if (new_target)
        reversal_goal = target;
    reversal_requested = forward || controller.turnaround_end >= 0 ||
        (!new_target && reversal_requested);
    controller.step(world, quat_from_angle_axis(goal, s17::up()));
}


extern "C" void s17_search_body_velocity(void* handle, float vx, float vy, float wz, float yaw)
{
    auto& s = *static_cast<SearchSession*>(handle);
    s.yaw_rate = wz;
    body_step(*s.controller, s.reversal_requested, vx, vy, wz, yaw);
}

extern "C" void s17_search_heading(void* handle, float vx, float vy, float yaw, float remaining)
{
    auto& s = *static_cast<SearchSession*>(handle);
    s.yaw_rate = 0;
    heading_step(*s.controller, s.reversal_requested, s.reversal_goal, vx, vy, yaw, remaining);
}

// Predict under a held robot-gamepad request without advancing the live matcher.
extern "C" void s17_robot_forecast(void* handle, double yaw, double goal, int finite,
    float vx, float vy, float wz, int steps, double* poses, int* frames)
{
    const auto& s = *static_cast<SearchSession*>(handle);
    auto forecast = *s.controller;
    bool requested = s.reversal_requested;
    float target = s.reversal_goal;
    for (int i = 0; i < steps; ++i)
    {
        if (finite)
            heading_step(forecast, requested, target, vx, vy, yaw, goal-yaw);
        else
            body_step(forecast, requested, vx, vy, wz, yaw);
        double* q = poses + i*s17::pose_size;
        forecast.write_pose(s.model.get(), q);
        frames[i] = forecast.frame;
        double next = std::atan2(2*(q[3]*q[6]+q[4]*q[5]), 1-2*(q[5]*q[5]+q[6]*q[6]));
        yaw += std::remainder(next-yaw, 2*M_PI);
    }
}

extern "C" void s17_robot_reset(void* handle)
{
    auto& s = *static_cast<SearchSession*>(handle);
    s.controller = std::make_unique<s17::Controller>(s.motion);
    s.reversal_requested = false;
    s.reversal_goal = s.yaw_rate = 0;
}

extern "C" void s17_reference_step(void* handle, float vx, float vy, float wz)
{
    auto& session = *static_cast<SearchSession*>(handle);
    step_reference(*session.controller, vx, vy, wz);
}

extern "C" void s17_reference_forecast(void* handle, float vx, float vy, float wz,
    int steps, double* output)
{
    const auto& session = *static_cast<SearchSession*>(handle);
    // Controller's copy owns its query buffer and shares only the read-only motion library.
    s17::Controller forecast = *session.controller;
    forecast.write_pose(session.model.get(), output);
    for (int i = 1; i <= steps; ++i)
    {
        step_reference(forecast, vx, vy, wz);
        forecast.write_pose(session.model.get(), output + i*s17::pose_size);
    }
}

// Tagged sequence experiment: match endpoints with the same normalized pose
// features as native search, then commit a contiguous, inertialized source span.
extern "C" int s17_pose_features(void* handle, int rows, int cols, float* out)
{
    auto& db = static_cast<SearchSession*>(handle)->motion.matching;
    if (rows != db.nframes() || cols != db.nfeatures()-12) return 0;
    for (int i=0; i<rows; ++i)
        for (int j=0; j<cols; ++j) *out++ = db.features(i,j);
    return 1;
}

extern "C" int s17_play_span(void* handle, int start, int ticks, double* out, int preview)
{
    auto& s = *static_cast<SearchSession*>(handle);
    std::unique_ptr<s17::Controller> copy;
    if (preview) copy = std::make_unique<s17::Controller>(*s.controller);
    auto& c = preview ? *copy : *s.controller;
    auto& db = s.motion.matching;
    if (start < 0 || start >= db.nframes() || ticks < 1 ||
        database_trajectory_index_clamp(db,start,ticks) != start+ticks) return 0;
    if (start != c.frame) c.transition_to(start);
    c.turnaround_end = start+ticks;
    for (int i=0; i<ticks; ++i) {
        c.step(vec3(), c.rotation);
        c.write_pose(s.model.get(),out+i*s17::pose_size);
    }
    return 1;
}

extern "C" int s17_turnaround_active(void* handle)
{
    return static_cast<SearchSession*>(handle)->controller->turnaround_end >= 0;
}

extern "C" void s17_virtual_root(void* handle, double* out)
{
    const auto& c = *static_cast<SearchSession*>(handle)->controller;
    auto yaw = [](quat q) {
        const vec3 f = quat_mul_vec3(q,vec3(0,0,1));
        return std::atan2(f.x,f.z);
    };
    const double values[] = {c.simulation_position.z, c.simulation_position.x,
        c.simulation_velocity.z, c.simulation_velocity.x,
        c.simulation_acceleration.z, c.simulation_acceleration.x,
        yaw(c.simulation_rotation), c.simulation_angular_velocity.y, yaw(c.desired_heading)};
    std::copy_n(values,9,out);
}

extern "C" void s17_local_plan(void* handle, double* out) {
    auto& s=*static_cast<SearchSession*>(handle);
    std::copy_n(s.controller->local_plan.begin(),12,out);
}
extern "C" void s17_search_snapshot(void* handle, int* result, double* pose, double* origin,
    double* trajectories, double* command)
{
    auto& session = *static_cast<SearchSession*>(handle);
    auto& controller = *session.controller;
    controller.update_model(session.model.get(), session.data.get());
    std::copy_n(session.data->qpos, s17::pose_size, pose);
    result[0] = controller.frame;
    result[1] = controller.transitions;
    origin[0] = controller.position.z;
    origin[1] = controller.position.x;
    write_path(controller.trajectory, trajectories);
    write_path(controller.matched_trajectory(), trajectories + 12);
    command[0] = controller.desired_velocity.z;
    command[1] = controller.desired_velocity.x;
    command[2] = session.yaw_rate;
    const vec3 facing = quat_mul_vec3(controller.desired_heading, vec3(0, 0, 1));
    command[3] = std::atan2(facing.x, facing.z);
}
#else
int main(int argc, char** argv)
{
    try
    {
        if (argc == 2 && std::string(argv[1]) == "--help")
        {
            s17::usage();
            return 0;
        }
        const s17::Options options = s17::parse_options(argc, argv);
        char error[1024] = {};
        const std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
            mj_loadXML(options.scene.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
        if (!model)
            throw std::runtime_error(error);
        const std::unique_ptr<mjData, decltype(&mj_deleteData)> data(mj_makeData(model.get()), mj_deleteData);
        if (!data)
            throw std::runtime_error("Cannot allocate MuJoCo data");

        s17::Motion motion;
        s17::load_motion(motion, options.motion_dir, options.source_fps, model.get(), data.get(),
            options.motion_selection, options.prepared_motion);
        std::cout << "biped_s17 | ";
        if (options.prepared_motion.empty())
            std::cout << motion.clips.size() - 1 << " curated locomotion segments + idle | ";
        else
            std::cout << motion.clips.size() << " prepared clips | ";
        std::cout << motion.matching.nframes() << " frames at " << s17::match_fps << " Hz" << std::endl;
        s17::Controller controller(motion);
        if (options.headless_steps)
            s17::run_headless(controller, model.get(), data.get(), options.headless_steps);
        else
            s17::run_viewer(controller, model.get(), data.get(), options.gamepad_db);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
#endif
