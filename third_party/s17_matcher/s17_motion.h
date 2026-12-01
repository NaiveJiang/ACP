#pragma once

#include "character.h"
#include "database.h"
#include "spring.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

namespace s17
{
namespace fs = std::filesystem;

constexpr int pose_size = 28;
constexpr int match_fps = 60;
constexpr float dt = 1.0f / match_fps;
constexpr int trajectory_stride = 20;
constexpr int trajectory_horizon = 3 * trajectory_stride;
constexpr int idle_frames = 2 * match_fps;
constexpr const char* default_motion_selection = "resources/s17_lafan1_selection.txt";
inline vec3 up() { return vec3{0, 1, 0}; }

enum MatchBone { Entity, Pelvis, LeftFoot, RightFoot, Chest, MatchBoneCount };

using Pose = std::array<mjtNum, pose_size>;
using PoseVelocity = std::array<float, pose_size>;

struct Turnaround
{
    int start;
    int end;
    vec3 entry_velocity;
    vec3 exit_direction;
    vec3 exit_facing;
    float forward_excursion;
    float lateral_excursion;
    float exit_speed;
    float yaw;
};

struct Motion
{
    database matching;
    std::vector<std::pair<int,int>> idle_ranges;
    std::array<std::vector<std::pair<int,int>>, 10> crossover_ranges; // lateral, forward, backward, fast forward; right/left pairs
    std::vector<Turnaround> turnarounds, step_corners;
    std::vector<float> turn_foot_cost;
    std::vector<float> narrow_walk_cost;
    std::vector<unsigned char> crossover_frame;
    std::vector<int> turn_landing;
    std::vector<Pose> poses;
    std::vector<PoseVelocity> velocities;
    std::vector<std::string> clips;
};

// MuJoCo uses X forward and Z up. The matcher uses Z forward and Y up.
inline vec3 match_position(const mjtNum* v)
{
    return vec3(v[1], v[2], v[0]);
}

inline quat match_rotation(const Pose& pose)
{
    return quat(pose[3], pose[5], pose[6], pose[4]);
}

inline std::vector<std::string> csv_fields(const std::string& line)
{
    std::vector<std::string> fields;
    size_t start = 0;
    for (size_t comma = line.find(','); comma != std::string::npos; comma = line.find(',', start))
    {
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
    fields.push_back(line.substr(start));
    return fields;
}

inline int column(const std::vector<std::string>& fields, const std::string& name, const fs::path& path)
{
    const auto field = std::find(fields.begin(), fields.end(), name);
    if (field == fields.end())
        throw std::runtime_error(path.string() + ": missing column " + name);
    return static_cast<int>(field - fields.begin());
}

inline std::vector<Pose> read_csv(const fs::path& path, const mjModel* model,
                                  std::vector<float>* foot_errors = nullptr, int* first_source_frame = nullptr)
{
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file, line))
        throw std::runtime_error("Cannot read " + path.string());
    if (!line.empty() && line.back() == '\r')
        line.pop_back();

    const auto fields = csv_fields(line);
    const int frame_column = column(fields, "Frame", path);
    const std::array<const char*, 7> root_columns = {
        "root_translateX", "root_translateY", "root_translateZ",
        "root_rotateW", "root_rotateX", "root_rotateY", "root_rotateZ"
    };
    std::array<int, pose_size> columns{};
    for (size_t i = 0; i < root_columns.size(); ++i)
        columns[i] = column(fields, root_columns[i], path);
    for (int joint = 1; joint < model->njnt; ++joint)
        columns[model->jnt_qposadr[joint]] = column(fields, mj_id2name(model, mjOBJ_JOINT, joint), path);

    int last_column = std::max(frame_column, *std::max_element(columns.begin(), columns.end()));
    std::vector<int> foot_columns;
    if (foot_errors)
    {
        for (const char* name : {"LeftFoot_pos_err", "RightFoot_pos_err", "LeftToe_pos_err", "RightToe_pos_err"})
        {
            const auto field = std::find(fields.begin(), fields.end(), name);
            if (field == fields.end())
                continue;
            const int index = static_cast<int>(field - fields.begin());
            foot_columns.push_back(index);
            last_column = std::max(last_column, index);
        }
    }
    std::vector<Pose> poses;
    double first_frame = 0;
    std::vector<double> values(last_column + 1);
    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        const char* cursor = line.c_str();
        for (int i = 0; i <= last_column; ++i)
        {
            char* end;
            values[i] = std::strtod(cursor, &end);
            if (end == cursor || !std::isfinite(values[i]) ||
                (*end != ',' && (*end != '\0' || i != last_column)))
                throw std::runtime_error(path.string() + ": invalid CSV at line " + std::to_string(poses.size() + 2));
            cursor = end + 1;
        }

        if (poses.empty())
        {
            first_frame = values[frame_column];
            if (first_frame < 0 || first_frame > INT_MAX || std::floor(first_frame) != first_frame)
                throw std::runtime_error(path.string() + ": invalid first source frame");
            if (first_source_frame)
                *first_source_frame = static_cast<int>(first_frame);
        }
        if (values[frame_column] != first_frame + static_cast<double>(poses.size()))
            throw std::runtime_error(path.string() + ": expected consecutive frame numbers");

        Pose pose;
        for (int i = 0; i < pose_size; ++i)
            pose[i] = values[columns[i]];
        if (mju_normalize4(pose.data() + 3) < 1e-9)
            throw std::runtime_error(path.string() + ": invalid root quaternion");
        poses.push_back(pose);
        if (foot_errors)
        {
            float error = 0;
            for (int index : foot_columns)
                error = std::max(error, static_cast<float>(values[index]));
            foot_errors->push_back(error);
        }
    }
    if (poses.empty())
        throw std::runtime_error(path.string() + ": no poses");
    return poses;
}

inline int body_id(const mjModel* model, const char* name)
{
    const int id = mj_name2id(model, mjOBJ_BODY, name);
    if (id < 0)
        throw std::runtime_error(std::string("Missing S17 body ") + name);
    return id;
}

struct MirrorJoint
{
    int source;
    float sign;
};

using MirrorMap = std::array<MirrorJoint, pose_size>;

inline MirrorMap build_mirror_map(const mjModel* model)
{
    MirrorMap joints{};
    for (int joint = 1; joint < model->njnt; ++joint)
    {
        std::string other = mj_id2name(model, mjOBJ_JOINT, joint);
        const auto side = other.find("_l");
        if (side != std::string::npos)
            other[side + 1] = 'r';
        else if (const auto right = other.find("_r"); right != std::string::npos)
            other[right + 1] = 'l';

        const int source = mj_name2id(model, mjOBJ_JOINT, other.c_str());
        if (source < 0)
            throw std::runtime_error("Missing mirrored S17 joint " + other);
        const mjtNum* axis = model->jnt_axis + 3 * joint;
        const mjtNum* source_axis = model->jnt_axis + 3 * source;
        const mjtNum reflected_axis[3] = {-source_axis[0], source_axis[1], -source_axis[2]};
        const float direction = mju_dot3(axis, reflected_axis);
        if (std::abs(direction) < 0.999f)
            throw std::runtime_error("S17 joint axes do not mirror for " + other);
        joints[model->jnt_qposadr[joint]] = {model->jnt_qposadr[source], std::copysign(1.0f, direction)};
    }
    return joints;
}

inline Pose mirror_pose(const Pose& source, const MirrorMap& joints)
{
    // Reflect positions and rotations across the robot's sagittal plane.
    Pose pose = source;
    pose[1] = -source[1];
    pose[4] = -source[4];
    pose[6] = -source[6];
    for (int i = 7; i < pose_size; ++i)
        pose[i] = joints[i].sign * source[joints[i].source];
    return pose;
}

struct SourceRange
{
    int start;
    int stop;
};

inline std::vector<SourceRange> locomotion_ranges(const std::vector<Pose>& poses,
    const std::vector<float>& foot_errors, double fps, float idle_height, bool running)
{
    const int count = static_cast<int>(poses.size());
    const int sample_radius = std::max(1, static_cast<int>(std::lround(0.10 * fps)));
    const int padding = static_cast<int>(std::ceil(0.15 * fps));
    const int min_length = static_cast<int>(std::ceil((trajectory_horizon + 20) * dt * fps)) + 1;
    const float min_height = idle_height - (running ? 0.145f : 0.125f);
    const float min_upright = std::cos((running ? 32.0f : 25.0f) * PIf / 180);
    const float max_speed = running ? 4.0f : 2.5f;
    std::vector<float> yaw(count);
    for (int i = 0; i < count; ++i)
    {
        const vec3 forward = quat_mul_vec3(match_rotation(poses[i]), vec3(0, 0, 1));
        yaw[i] = std::atan2(forward.x, forward.z);
    }

    std::vector<SourceRange> ranges;
    int start = sample_radius;
    for (int i = sample_radius; i <= count - sample_radius; ++i)
    {
        if (i < count - sample_radius)
        {
            const auto& pose = poses[i];
            const vec3 velocity = (match_position(poses[i + sample_radius].data()) -
                                   match_position(poses[i - sample_radius].data())) * (fps / (2 * sample_radius));
            const float yaw_speed = std::remainder(yaw[i + sample_radius] - yaw[i - sample_radius], 2 * PIf)
                                    * (fps / (2 * sample_radius));
            const float yaw_step = std::remainder(yaw[i] - yaw[i - 1], 2 * PIf) * fps;
            const float upright = quat_mul_vec3(match_rotation(pose), up()).y;
            if (pose[2] >= min_height && pose[2] <= idle_height + 0.10f && upright >= min_upright &&
                std::abs(velocity.y) <= 1.2f && std::hypot(velocity.x, velocity.z) <= max_speed &&
                std::abs(yaw_speed) <= 3.0f && std::abs(yaw_step) <= 4.5f && foot_errors[i] <= 0.10f)
                continue;
        }
        if (i - start - 2 * padding >= min_length)
            ranges.push_back({start + padding, i - padding});
        start = i + 1;
    }
    return ranges;
}

struct ClipSelection
{
    std::string take;
    SourceRange range;
    std::string gait;
    std::string purpose;
};

inline std::vector<ClipSelection> read_selection(const fs::path& path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot read motion selection " + path.string());

    std::vector<ClipSelection> clips;
    int idle_count = 0;
    std::string line;
    int line_number = 0;
    while (std::getline(file, line))
    {
        ++line_number;
        line = line.substr(0, line.find('#'));
        std::istringstream fields(line);
        ClipSelection clip;
        std::string extra;
        if (!(fields >> clip.take))
            continue;
        if (!(fields >> clip.range.start >> clip.range.stop >> clip.gait >> clip.purpose) || fields >> extra ||
            clip.take.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != std::string::npos ||
            clip.range.start < 0 || clip.range.stop <= clip.range.start ||
            (clip.gait != "idle" && clip.gait != "walk" && clip.gait != "run") ||
            (clip.gait == "idle" && ++idle_count > 1))
            throw std::runtime_error(path.string() + ": invalid clip selection at line " + std::to_string(line_number));
        clips.push_back(std::move(clip));
    }
    if (clips.empty())
        throw std::runtime_error(path.string() + ": empty motion selection");

    std::stable_sort(clips.begin(), clips.end(), [](const ClipSelection& a, const ClipSelection& b) {
        if ((a.gait == "idle") != (b.gait == "idle"))
            return a.gait == "idle";
        return a.take < b.take;
    });
    return clips;
}

inline void append_clip(Motion& motion, std::vector<int>& starts, std::vector<int>& stops,
    const std::vector<Pose>& source, SourceRange range, double source_fps,
    const std::string& label, const MirrorMap* mirror_joints)
{
    const int start = static_cast<int>(motion.poses.size());
    starts.push_back(start);
    motion.clips.push_back(label);
    const double stride = source_fps / match_fps;
    const int frames = static_cast<int>(std::floor((range.stop - range.start - 1) / stride)) + 1;
    for (int frame = 0; frame < frames; ++frame)
    {
        const double sample = std::min(range.start + frame * stride, static_cast<double>(range.stop - 1));
        const size_t prev = static_cast<size_t>(sample);
        const size_t next = std::min(prev + 1, static_cast<size_t>(range.stop - 1));
        const double fraction = sample - prev;
        Pose pose;
        for (int i = 0; i < pose_size; ++i)
            pose[i] = source[prev][i] + fraction * (source[next][i] - source[prev][i]);
        const quat rotation = quat_slerp_shortest_approx(match_rotation(source[prev]),
            match_rotation(source[next]), fraction);
        pose[3] = rotation.w;
        pose[4] = rotation.z;
        pose[5] = rotation.x;
        pose[6] = rotation.y;
        motion.poses.push_back(pose);
    }
    const int stop = static_cast<int>(motion.poses.size());
    stops.push_back(stop);
    if (mirror_joints)
    {
        starts.push_back(stop);
        motion.clips.push_back(label + " mirrored");
        for (int i = start; i < stop; ++i)
            motion.poses.push_back(mirror_pose(motion.poses[i], *mirror_joints));
        stops.push_back(static_cast<int>(motion.poses.size()));
    }
}

// Least-squares cubic fit, with the same per-clip edge interpolation as the demo.
// The four polynomials are orthogonal over the evenly spaced, symmetric samples.
inline std::vector<double> cubic_smoothing_weights(int window)
{
    const int half = window / 2;
    double sum2 = 0;
    double sum4 = 0;
    for (int i = -half; i <= half; ++i)
    {
        const double x2 = static_cast<double>(i) * i;
        sum2 += x2;
        sum4 += x2 * x2;
    }

    std::vector<std::array<double, 4>> basis(window);
    std::array<double, 4> norms{};
    for (int i = 0; i < window; ++i)
    {
        const double x = i - half;
        basis[i] = {1.0, x, x * x - sum2 / window, x * (x * x - sum4 / sum2)};
        for (size_t j = 0; j < norms.size(); ++j)
            norms[j] += basis[i][j] * basis[i][j];
    }

    std::vector<double> weights(window * window);
    for (int output = 0; output < window; ++output)
        for (int input = 0; input < window; ++input)
            for (size_t j = 0; j < norms.size(); ++j)
                weights[output * window + input] += basis[output][j] * basis[input][j] / norms[j];
    return weights;
}

inline vec3 smooth_sample(const std::vector<vec3>& track, int frame, int window,
                          const std::vector<double>& weights)
{
    const int start = std::clamp(frame - window / 2, 0, static_cast<int>(track.size()) - window);
    const int row = (frame - start) * window;
    vec3 result;
    for (int i = 0; i < window; ++i)
        result = result + static_cast<float>(weights[row + i]) * track[start + i];
    return result;
}

inline void load_prepared_ranges(Motion& motion, std::vector<int>& starts, std::vector<int>& stops,
    const fs::path& catalogue, const mjModel* model)
{
    std::ifstream input(catalogue);
    if (!input)
        throw std::runtime_error("Cannot read " + catalogue.string());
    std::string file;
    while (std::getline(input, file))
    {
        if (file.empty())
            continue;
        const fs::path path = catalogue.parent_path() / file;
        const auto poses = read_csv(path, model);
        if (poses.size() <= trajectory_horizon + 20)
            throw std::runtime_error(path.string() + ": prepared clip is too short for matching");
        starts.push_back(static_cast<int>(motion.poses.size()));
        const auto group = fs::path(file).parent_path();
        const std::array<const char*, 10> groups = {"crossover_right", "crossover_left",
            "crossover_forward_right", "crossover_forward_left", "crossover_backward_right", "crossover_backward_left",
            "crossover_fast_forward_right", "crossover_fast_forward_left",
            "crossover_fast_right", "crossover_fast_left"};
        for (size_t i = 0; i < groups.size(); ++i)
            if (group == groups[i])
                motion.crossover_ranges[i].emplace_back(starts.back(), starts.back() + int(poses.size()));
        if (group == "idle")
            motion.idle_ranges.emplace_back(starts.back(), starts.back() + int(poses.size()));
        motion.clips.push_back(path.stem().string());
        motion.poses.insert(motion.poses.end(), poses.begin(), poses.end());
        stops.push_back(static_cast<int>(motion.poses.size()));
    }
    if (starts.empty())
        throw std::runtime_error("No prepared motion clips in " + catalogue.string());
}

inline void load_selected_ranges(Motion& motion, std::vector<int>& starts, std::vector<int>& stops,
    const fs::path& directory, double source_fps, const fs::path& selection, const mjModel* model)
{
    const auto clips = read_selection(selection);
    const MirrorMap mirror_joints = build_mirror_map(model);
    Pose neutral;
    std::copy_n(model->qpos0, pose_size, neutral.begin());
    const fs::path zero_pose = directory / "lafan1_zero_frame0.csv";
    if (fs::is_regular_file(zero_pose))
        neutral = read_csv(zero_pose, model).front();
    neutral[0] = neutral[1] = 0;

    if (clips.front().gait == "idle")
    {
        const auto& clip = clips.front();
        const fs::path path = directory / (clip.take + ".csv");
        if (fs::is_regular_file(path))
        {
            int first = 0;
            const auto source = read_csv(path, model, nullptr, &first);
            const int start = clip.range.start - first;
            const int stop = std::min(clip.range.stop - first, static_cast<int>(source.size()));
            if (start >= 0 && stop - start > source_fps)
            {
                append_clip(motion, starts, stops, source, {start, stop}, source_fps,
                    clip.take + " [" + std::to_string(clip.range.start) + "-" +
                    std::to_string(stop + first - 1) + "] idle", nullptr);
            }
        }
    }
    if (starts.empty())
    {
        motion.poses.assign(idle_frames, neutral);
        motion.clips.push_back("idle (S17 neutral)");
        starts.push_back(0);
        stops.push_back(idle_frames);
    }

    std::string loaded_take;
    std::vector<Pose> source;
    std::vector<float> foot_errors;
    std::vector<SourceRange> valid_ranges;
    int first_source_frame = 0;
    std::string filtered_gait;
    for (const auto& clip : clips)
    {
        if (clip.gait == "idle")
            continue;
        if (clip.take != loaded_take)
        {
            loaded_take = clip.take;
            const fs::path path = directory / (clip.take + ".csv");
            source.clear();
            foot_errors.clear();
            filtered_gait.clear();
            if (fs::is_regular_file(path))
                source = read_csv(path, model, &foot_errors, &first_source_frame);
        }
        if (source.empty())
            continue;
        if (clip.gait != filtered_gait)
        {
            filtered_gait = clip.gait;
            valid_ranges = locomotion_ranges(source, foot_errors, source_fps, neutral[2], clip.gait == "run");
        }
        for (const auto valid : valid_ranges)
        {
            const SourceRange range{
                std::max(valid.start, clip.range.start - first_source_frame),
                std::min(valid.stop, clip.range.stop - first_source_frame)
            };
            if (range.stop <= range.start)
                continue;
            const int frames = static_cast<int>(std::floor((range.stop - range.start - 1) * match_fps / source_fps)) + 1;
            if (frames < trajectory_horizon + 20)
                continue;
            const std::string label = clip.take + " [" + std::to_string(range.start + first_source_frame) + "-" +
                std::to_string(range.stop + first_source_frame - 1) + "] " + clip.purpose;
            append_clip(motion, starts, stops, source, range, source_fps, label, &mirror_joints);
        }
    }
    if (starts.size() == 1)
        throw std::runtime_error("No selected locomotion segment in " + directory.string() +
            " passed the S17 pose and trajectory filters from " + selection.string());
}

inline void find_turnarounds(Motion& motion, const database& db, int clip)
{
    const int end = db.range_stops(clip);
    for (int start = db.range_starts(clip); start + 50 < end; ++start)
    {
        const vec3 origin = db.bone_positions(start, Entity);
        const quat basis = db.bone_rotations(start, Entity);
        const vec3 initial_forward = quat_mul_vec3(basis, vec3(0, 0, 1));
        const vec3 entry = (db.bone_positions(start + 8, Entity) - origin) / (8 * dt);
        if (dot(entry, initial_forward) < 0.65f || dot(entry, initial_forward) < 0.82f * length(entry))
            continue;

        float excursion = 0, lateral = 0;
        float lowest_speed = FLT_MAX;
        float yaw = 0.0f;
        for (int frame = start + 1; frame + 10 < end && frame <= start + 100; ++frame)
        {
            yaw += quat_differentiate_angular_velocity(db.bone_rotations(frame, Entity),
                db.bone_rotations(frame - 1, Entity), 1.0f).y;
            const vec3 displacement = db.bone_positions(frame, Entity) - origin;
            excursion = std::max(excursion, dot(displacement, initial_forward));
            lateral = std::max(lateral, std::abs(quat_inv_mul_vec3(basis, displacement).x));
            lowest_speed = std::min(lowest_speed, length(db.bone_velocities(frame, Entity)));
            if (excursion > 0.42f)
                break;
            if (frame - start < 40 || (frame - start - 40) % 3 != 0 || lowest_speed > 0.62f)
                continue;

            const vec3 exit_facing = quat_mul_vec3(db.bone_rotations(frame, Entity), vec3(0, 0, 1));
            const vec3 exit = (db.bone_positions(frame + 10, Entity) - db.bone_positions(frame, Entity)) / (10 * dt);
            if (dot(exit, exit_facing) < 0.70f || dot(exit, exit_facing) < 0.78f * length(exit) ||
                dot(initial_forward, exit_facing) > -0.70f || dot(normalize(entry), normalize(exit)) > -0.70f)
                continue;

            motion.turnarounds.push_back({start, frame, quat_inv_mul_vec3(basis, entry),
                quat_inv_mul_vec3(basis, normalize(exit)), quat_inv_mul_vec3(basis, exit_facing), excursion, lateral, length(exit), yaw});
        }
    }
}

// Index a single swing from low foot through lift and landing, with one planted support.
inline void find_step_corners(Motion& motion, int first, const std::vector<std::array<vec3, 2>>& feet)
{
    const auto& db = motion.matching;
    const int count = int(feet.size());
    for (int a = 8; a + 20 < count; ++a)
    {
        const int start = first + a;
        const quat basis = db.bone_rotations(start, Entity);
        const vec3 origin = db.bone_positions(start, Entity);
        const vec3 entry = quat_inv_mul_vec3(basis, origin - db.bone_positions(start-8, Entity)) / (8*dt);
        if (entry.z < .30f || entry.z < .75f * length(entry))
            continue;
        for (int swing = 0; swing < 2; ++swing)
        {
            const int support = 1-swing;
            if (std::abs(feet[a][swing].y - feet[a][support].y) > .018f)
                continue;
            bool raised = false;
            float forward = 0, lateral = 0;
            for (int b = a+1; b+8 < count && b <= a+60; ++b)
            {
                const vec3 drift = feet[b][support] - feet[a][support];
                if (std::hypot(drift.x, drift.z) > .085f || drift.y > .035f)
                    break;
                const int end = first + b;
                const vec3 displacement = quat_inv_mul_vec3(basis, db.bone_positions(end, Entity) - origin);
                forward = std::max(forward, displacement.z);
                lateral = std::max(lateral, std::abs(displacement.x));
                const float lift = feet[b][swing].y - feet[b][support].y;
                raised |= lift > .032f;
                if (!raised || lift > .012f)
                    continue;
                const vec3 exit = quat_inv_mul_vec3(basis, db.bone_positions(end+8, Entity)
                                                           - db.bone_positions(end, Entity)) / (8*dt);
                const vec3 facing = quat_mul_vec3(quat_inv_mul(basis, db.bone_rotations(end, Entity)), vec3(0,0,1));
                const float yaw = std::atan2(facing.x, facing.z);
                if (length(exit) > .30f && dot(normalize(exit), facing) > .75f && std::abs(yaw) > .35f)
                    motion.step_corners.push_back({start, end, entry, normalize(exit), facing,
                                                   forward, lateral, length(exit), yaw});
                break;
            }
        }
    }
}

inline void load_motion(Motion& motion, const fs::path& directory, double source_fps,
    const mjModel* model, mjData* data, const fs::path& selection = default_motion_selection,
    const fs::path& prepared = {})
{
    if (model->nq != pose_size || model->njnt != 22 || model->jnt_type[0] != mjJNT_FREE)
        throw std::runtime_error("Expected biped_s17 with a floating base and 21 hinge joints");
    for (int joint = 1; joint < model->njnt; ++joint)
    {
        if (model->jnt_type[joint] != mjJNT_HINGE || !mj_id2name(model, mjOBJ_JOINT, joint))
            throw std::runtime_error("Expected named S17 hinge joints");
    }
    const std::array<int, Chest> bodies = {
        -1, body_id(model, "waist_yaw_link"),
        body_id(model, "leg_l6_link"), body_id(model, "leg_r6_link")
    };
    std::vector<int> starts;
    std::vector<int> stops;
    if (prepared.empty())
        load_selected_ranges(motion, starts, stops, directory, source_fps, selection, model);
    else
        load_prepared_ranges(motion, starts, stops, prepared, model);

    auto& db = motion.matching;
    const int frames = static_cast<int>(motion.poses.size());
    db.bone_parents.resize(MatchBoneCount);
    db.bone_parents.set(Entity);
    db.bone_parents(Entity) = -1;
    db.bone_positions.resize(frames, MatchBoneCount);
    db.bone_rotations.resize(frames, MatchBoneCount);
    db.bone_velocities.resize(frames, MatchBoneCount);
    db.bone_angular_velocities.resize(frames, MatchBoneCount);
    db.range_starts.resize(starts.size());
    db.range_stops.resize(stops.size());
    std::copy(starts.begin(), starts.end(), db.range_starts.data);
    std::copy(stops.begin(), stops.end(), db.range_stops.data);
    motion.velocities.resize(frames);
    motion.turn_foot_cost.resize(frames);
    motion.narrow_walk_cost.resize(frames);
    motion.crossover_frame.assign(frames, 0);
    for (const auto& group : motion.crossover_ranges)
        for (const auto& [begin, end] : group)
            std::fill(motion.crossover_frame.begin()+begin, motion.crossover_frame.begin()+end, 1);
    motion.turn_landing.resize(frames);

    constexpr int position_window = 31;
    constexpr int direction_window = 61;
    const auto position_weights = cubic_smoothing_weights(position_window);
    const auto direction_weights = cubic_smoothing_weights(direction_window);
    for (size_t clip = 0; clip < starts.size(); ++clip)
    {
        const int start = starts[clip];
        const int count = stops[clip] - start;
        std::vector<std::array<vec3, 2>> soles(count);
        std::vector<vec3> chest_positions(count);
        std::vector<vec3> pelvis_directions(count);
        for (int i = 0; i < count; ++i)
        {
            const int frame = start + i;
            const Pose& pose = motion.poses[frame];
            std::copy(pose.begin(), pose.end(), data->qpos);
            mj_kinematics(model, data);
            for (int foot = 0; foot < 2; ++foot)
            {
                const int body = bodies[foot == 0 ? LeftFoot : RightFoot];
                const mjtNum offset[3] = {0.0486, 0, -0.04};
                mjtNum center[3];
                mju_mulMatVec3(center, data->xmat + 9 * body, offset);
                mju_addTo3(center, data->xpos + 3 * body);
                soles[i][foot] = match_position(center);
            }
            chest_positions[i] = vec3(pose[1], 0, pose[0]);
            const mjtNum* pelvis = data->xmat + 9 * bodies[Pelvis];
            pelvis_directions[i] = normalize(vec3(pelvis[3], 0, pelvis[0]));
            for (int bone = Pelvis; bone < Chest; ++bone)
                db.bone_positions(frame, bone) = match_position(data->xpos + 3 * bodies[bone]);
        }

        // Score narrow straight-walking ranges using sole centers in the root heading frame.
        // Do this before blending so the matcher can select an intact alternative stride.
        std::vector<double> cumulative(count+1);
        for (int i = 0; i < count; ++i)
        {
            const vec3 forward = quat_mul_vec3(match_rotation(motion.poses[start+i]), vec3(0,0,1));
            const vec3 left = normalize(vec3(forward.z, 0, -forward.x));
            const float width = dot(soles[i][0] - soles[i][1], left);
            const float narrow = std::max(0.f, (.16f - width) / .04f);
            cumulative[i+1] = cumulative[i] + narrow*narrow;
        }
        for (int i = 0; i < count; ++i)
        {
            const int end = std::min(i + trajectory_horizon, count);
            motion.narrow_walk_cost[start+i] = (cumulative[end] - cumulative[i]) / (end-i);
        }

        // Evaluate the next second in the recorded world frame before root alignment.
        for (int i = 0; i < count; ++i)
        {
            const int end = std::min(i + trajectory_horizon, count - 1);
            float peak[2] = {}, slip = 0, grounded = 0;
            for (int k = i; k < end; ++k)
                for (int f = 0; f < 2; ++f)
                {
                    const vec3 foot = soles[k][f];
                    const float lift = foot.y - soles[k][1-f].y;
                    peak[f] = std::max(peak[f], lift);
                    if (lift <= 0.015f)
                    {
                        const vec3 d = soles[k+1][f] - foot;
                        slip += (d.x*d.x + d.z*d.z) / (dt*dt);
                        grounded += 1;
                    }
                }
            // Find a complete alternating step pair, including the second touchdown.
            bool raised[2] = {}, landed[2] = {};
            motion.turn_landing[start+i] = start+i;
            for (int k = i; k < std::min(count, i + 2 * trajectory_horizon); ++k)
            {
                for (int f = 0; f < 2; ++f)
                {
                    const float height = soles[k][f].y - soles[k][1-f].y;
                    raised[f] |= height > .028f;
                    landed[f] |= raised[f] && height < .010f;
                }
                if (landed[0] && landed[1])
                {
                    motion.turn_landing[start+i] = start+k;
                    break;
                }
            }
            const float missing_lift = std::max(0.0f, 1.0f - std::min(peak[0], peak[1]) / .045f);
            // A wide stance without forward steps is a poor straight-walk candidate.
            const vec3 travel = chest_positions[end] - chest_positions[i];
            const float seconds = std::max(1, end-i) * dt;
            const float slow = std::max(0.f, 1.f - length(travel) / (.45f * seconds));
            motion.narrow_walk_cost[start+i] += 3.f * slow*slow + 2.f * missing_lift*missing_lift;
            motion.turn_foot_cost[start+i] = slip / std::max(grounded, 1.0f) / (.08f*.08f)
                + 8.0f * missing_lift * missing_lift;
        }

        // Use horizontal chest travel and pelvis direction for the simulation bone.
        // Keep the chest residual in the animated pose so this filter only affects matching.
        for (int i = 0; i < count; ++i)
        {
            const int frame = start + i;
            const vec3 root = count >= position_window
                ? smooth_sample(chest_positions, i, position_window, position_weights) : chest_positions[i];
            const vec3 facing = count >= direction_window
                ? smooth_sample(pelvis_directions, i, direction_window, direction_weights) : pelvis_directions[i];
            const quat rotation = quat_from_angle_axis(std::atan2(facing.x, facing.z), up());
            db.bone_positions(frame, Entity) = root;
            db.bone_rotations(frame, Entity) = rotation;
            db.bone_positions(frame, Chest) = chest_positions[i];
            for (int bone = Pelvis; bone < MatchBoneCount; ++bone)
            {
                db.bone_positions(frame, bone) = quat_inv_mul_vec3(rotation, db.bone_positions(frame, bone) - root);
                db.bone_rotations(frame, bone) = quat();
            }
        }

        for (int frame = starts[clip]; frame < stops[clip]; ++frame)
        {
            const int prev = std::max(frame - 1, starts[clip]);
            const int next = std::min(frame + 1, stops[clip] - 1);
            const float sample_dt = (next - prev) * dt;
            for (int bone = 0; bone < MatchBoneCount; ++bone)
            {
                db.bone_velocities(frame, bone) =
                    (db.bone_positions(next, bone) - db.bone_positions(prev, bone)) / sample_dt;
                db.bone_angular_velocities(frame, bone) = quat_differentiate_angular_velocity(
                    db.bone_rotations(next, bone), db.bone_rotations(prev, bone), sample_dt);
            }
            for (int i = 0; i < pose_size; ++i)
                motion.velocities[frame][i] = (motion.poses[next][i] - motion.poses[prev][i]) / sample_dt;
        }
        find_step_corners(motion, start, soles);
    }
    for (int clip = 0; clip < db.range_starts.size; ++clip)
        find_turnarounds(motion, db, clip);
    database_build_matching_features(db, 0.75f, 1.0f, 1.0f, 1.0f, 1.5f, LeftFoot, RightFoot, Pelvis);
}
}  // namespace s17
