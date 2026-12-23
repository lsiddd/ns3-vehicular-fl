// SPDX-License-Identifier: GPL-2.0-only
#ifndef NS3_FL_RADIO_H
#define NS3_FL_RADIO_H

#include "ns3/fl-application.h"
#include "ns3/ipv4-interface-container.h"
#include "ns3/net-device-container.h"
#include "ns3/node-container.h"

namespace ns3
{

/** Shared access-network outputs used to install the application topology. */
struct FlAccess
{
    Ptr<Node> pgw;                       //!< Packet gateway.
    Ipv4Address defaultGateway;          //!< UE-side default route address.
    NetDeviceContainer devices;          //!< Vehicle devices in trace order.
    Ipv4InterfaceContainer interfaces;   //!< Assigned UE addresses.
    std::function<void(uint32_t)> enter; //!< Begin UE registration for a vehicle index.
    std::function<void(uint32_t)> leave; //!< Release a departing vehicle index.
};

/**
 * Install the requested cellular stack and trace its RRC events.
 *
 * @param rat "lte" or "nr".
 * @param config Resolved network profile.
 * @param stations Base station nodes with installed mobility.
 * @param vehicles UE nodes with installed mobility and Internet stacks.
 * @param ids Stable FL and background vehicle IDs in node order.
 * @param stop End of the simulation.
 * @param trace Event sink that outlives the simulation.
 * @return IP endpoints and lifecycle operations.
 */
FlAccess InstallFlAccess(const std::string& rat,
                         const FlJson& config,
                         const NodeContainer& stations,
                         const NodeContainer& vehicles,
                         const std::vector<uint32_t>& ids,
                         Time stop,
                         const FlTrace& trace);

} // namespace ns3

#endif
