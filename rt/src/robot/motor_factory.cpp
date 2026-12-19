#include "obot/robot/motor_factory.h"

#include <algorithm>
#include <map>
#include <stdexcept>

#include <motor_can.h>
#include <motor_manager.h>

#include "obot/actuator/feetech.h"

namespace obot::robot {

namespace {
std::shared_ptr<Motor> open_usb_motor(const std::string& name) {
    MotorManager finder;
    std::vector<std::shared_ptr<Motor>> found;
    try {
        found = finder.get_motors_by_name({name}, false);
    } catch (const std::exception&) {
        std::string present;
        try {
            for (const auto& m : finder.get_connected_motors(false))
                present += (present.empty() ? "" : ", ") + m->name();
        } catch (const std::exception&) {
        }
        throw std::runtime_error("usb: no board named " + name +
                                 "; boards present: " + (present.empty() ? "none" : present));
    }
    if (found[0]->lock() != 0) {
        throw std::runtime_error("usb: board " + name + " is in use by another program");
    }
    return found[0];
}

std::shared_ptr<Motor> open_can_motor(const std::string& interface, int id) {
    const std::string address = interface + ":" + std::to_string(id);
    try {
        return std::make_shared<MotorCAN>(address);
    } catch (const std::exception& e) {
        throw std::runtime_error("can: node " + address + ": " + e.what());
    }
}
}  // namespace

std::shared_ptr<sim::SimMotor> make_sim_motor(const JointConfig& joint, const RobotConfig& config) {
    // The simulated plant lives in the drive's frame: undo the joint's direction and zero.
    sim::ObotDeviceParams p;
    p.plant = joint.sim_plant;
    const float dir = joint.transmission.direction;
    const float zero = joint.transmission.zero_offset;
    if (!joint.continuous) {
        const float a = dir * (joint.sim_plant.q_min + zero);
        const float b = dir * (joint.sim_plant.q_max + zero);
        p.plant.q_min = std::min(a, b);
        p.plant.q_max = std::max(a, b);
    }
    p.gear_ratio = joint.transmission.gear_ratio;
    p.torque_constant = joint.transmission.torque_constant;
    p.current_limit = joint.sim_current_limit;
    p.position_wrap = joint.wrap * joint.transmission.gear_ratio;
    // Like a drive configured with a host timeout a little longer than the comm watchdog.
    p.host_timeout_s =
        static_cast<float>(config.period_us) * 1e-6f * static_cast<float>(config.comm_timeout_cycles * 10);
    auto motor = std::make_shared<sim::SimMotor>(joint.name, p);
    motor->device().plant().q = dir * zero;
    return motor;
}

OpenedMotors open_motors(const RobotConfig& config) {
    OpenedMotors out;
    // One FeetechBus per serial line, with all of its joints' servos.
    std::map<int, std::shared_ptr<actuator::feetech::FeetechBus>> feetech;
    for (size_t b = 0; b < config.buses.size(); ++b) {
        const BusConfig& bus = config.buses[b];
        if (!bus.feetech || bus.interface == "sim") continue;
        std::vector<actuator::feetech::ServoConfig> servos;
        for (const JointConfig& joint : config.joints) {
            if (joint.bus_index == static_cast<int>(b)) servos.push_back({joint.id, joint.torque_limit});
        }
        try {
            feetech[static_cast<int>(b)] =
                actuator::feetech::open_bus(bus.serial, static_cast<int>(bus.bitrate), std::move(servos));
        } catch (const std::exception& e) {
            throw std::runtime_error("bus " + bus.name + ": " + e.what());
        }
    }
    for (const JointConfig& joint : config.joints) {
        const BusConfig& bus = config.buses[static_cast<size_t>(joint.bus_index)];
        if (bus.interface == "sim") {
            auto motor = make_sim_motor(joint, config);
            out.simulated.push_back(motor.get());
            out.motors.push_back(std::move(motor));
        } else if (bus.feetech) {
            out.motors.push_back(
                std::make_shared<actuator::feetech::FeetechMotor>(joint.name, feetech.at(joint.bus_index), joint.id));
        } else if (bus.interface == "usbrt") {
            out.motors.push_back(open_usb_motor(joint.usb_name));
        } else {
            out.motors.push_back(open_can_motor(bus.interface, joint.id));
        }
    }
    return out;
}

}  // namespace obot::robot
