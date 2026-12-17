#include "obot/actuator/obot_driver.h"

#include <algorithm>
#include <numbers>

namespace obot::actuator {

void ObotDriver::fill(const DriveCommand& command, uint32_t cycle, MotorCommand& mc) const {
    const Transmission& t = config_.transmission;
    // Joint quantities to motor quantities. The firmware's STATE controller works on motor
    // position in rad with gains in A/rad and A s/rad, and takes a current feed-forward.
    const float motor_per_joint = t.direction * t.gear_ratio;
    const float amp_per_nm = 1.0f / (t.torque_constant * t.gear_ratio);

    mc = MotorCommand{};
    mc.host_timestamp = cycle;
    switch (command.mode) {
        case ipc::JointMode::Idle:
            mc.mode_desired = config_.idle_damped ? DAMPED : OPEN;
            break;
        case ipc::JointMode::Damped:
            if (config_.damped_kd > 0) {
                mc.mode_desired = STATE;
                mc.state.kd = config_.damped_kd * amp_per_nm / t.gear_ratio;
            } else {
                mc.mode_desired = DAMPED;
            }
            break;
        case ipc::JointMode::Position:
        case ipc::JointMode::Impedance:
            if (config_.drive_position) {
                mc.mode_desired = POSITION;
                float goal = command.q;
                if (command.mode == ipc::JointMode::Impedance && config_.drive_stiffness > 0 && have_raw_) {
                    // The drive's own position loop is a spring of drive_stiffness: the torque
                    // our impedance asks for, put out by moving the drive's goal that far from
                    // where the joint is. Clamped to drive_tau_max.
                    float tau = command.kp * (command.q - status_.q) + command.kd * (command.qd - status_.qd) + command.tau;
                    if (config_.drive_tau_max > 0) tau = std::clamp(tau, -config_.drive_tau_max, config_.drive_tau_max);
                    goal = status_.q + tau / config_.drive_stiffness;
                }
                mc.position_desired = motor_per_joint * (goal + t.zero_offset);
                mc.velocity_desired = motor_per_joint * command.qd;
                mc.current_desired = t.direction * command.tau * amp_per_nm;
                break;
            }
            mc.mode_desired = STATE;
            mc.state.position_desired = motor_per_joint * (command.q + t.zero_offset);
            mc.state.velocity_desired = motor_per_joint * command.qd;
            mc.state.kp = command.kp * amp_per_nm / t.gear_ratio;
            mc.state.kd = command.kd * amp_per_nm / t.gear_ratio;
            mc.state.current_desired = t.direction * command.tau * amp_per_nm;
            break;
        case ipc::JointMode::Velocity:
            mc.mode_desired = VELOCITY;
            mc.velocity_desired = motor_per_joint * command.qd;
            mc.current_desired = t.direction * command.tau * amp_per_nm;
            break;
        case ipc::JointMode::Torque:
            mc.mode_desired = CURRENT;
            mc.current_desired = t.direction * command.tau * amp_per_nm;
            break;
    }
    if (command.clear_faults) mc.mode_desired = CLEAR_FAULTS;
}

void ObotDriver::on_status(const MotorStatus& ms, int64_t rx_time_ns) {
    const Transmission& t = config_.transmission;
    const float raw =
        config_.output_encoder ? t.direction * ms.joint_position : t.direction * ms.motor_position / t.gear_ratio;
    if (config_.wrap > 0 && have_raw_) {
        // A wheel's drive keeps its position within one stretch (a revolution) and jumps
        // back by that much at the end of it. Here the turns are added up again, so the
        // position is continuous: for odometry, for plots, and for anything that takes
        // differences.
        float step = raw - last_raw_;
        if (step > config_.wrap / 2) step -= config_.wrap;
        if (step < -config_.wrap / 2) step += config_.wrap;
        unwrapped_ += step;
    } else {
        unwrapped_ = raw;
    }
    last_raw_ = raw;
    have_raw_ = true;
    status_.q = static_cast<float>(unwrapped_ - t.zero_offset);
    status_.qd =
        config_.output_encoder ? t.direction * ms.joint_velocity : t.direction * ms.motor_velocity / t.gear_ratio;
    if (config_.velocity_filter_hz > 0) {
        // Firmware that reports the encoder's step of one fast loop has a velocity of a few
        // rad/s in steps at standstill.
        const float dt = static_cast<float>(rx_time_ns - last_position_ns_) * 1e-9f;
        if (last_position_ns_ == 0) {
            filtered_qd_ = 0;
        } else if (dt > 0) {
            const float rc = 1.0f / (2.0f * std::numbers::pi_v<float> * config_.velocity_filter_hz);
            filtered_qd_ += dt / (dt + rc) * (static_cast<float>(unwrapped_ - last_position_) / dt - filtered_qd_);
        }
        if (dt > 0 || last_position_ns_ == 0) {
            last_position_ = unwrapped_;
            last_position_ns_ = rx_time_ns;
        }
        status_.qd = filtered_qd_;
    }
    status_.tau =
        config_.torque_sensor ? t.direction * ms.torque : t.direction * ms.iq * t.torque_constant * t.gear_ratio;
    status_.error = ms.flags.error.all;
    // FAULT mode, or the firmware's summary fault bit.
    status_.fault = ms.flags.mode == FAULT || ms.flags.error.fault;
    if (ms.rr_data.type == FLOAT) {
        if (ms.rr_data.index == MOTOR_TEMPERATURE_INDEX) status_.temperature = ms.rr_data.data;
        if (ms.rr_data.index == BUS_VOLTAGE_INDEX) status_.bus_voltage = ms.rr_data.data;
    }
    status_.rx_time_ns = rx_time_ns;
    ++status_.rx_count;
}

}  // namespace obot::actuator
