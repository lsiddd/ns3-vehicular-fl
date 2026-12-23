// SPDX-License-Identifier: GPL-2.0-only
#include "ns3/config.h"
#include "ns3/fl-application.h"
#include "ns3/inet-socket-address.h"
#include "ns3/internet-stack-helper.h"
#include "ns3/ipv4-address-helper.h"
#include "ns3/ipv4-global-routing-helper.h"
#include "ns3/point-to-point-helper.h"
#include "ns3/simulator.h"
#include "ns3/string.h"
#include "ns3/tcp-socket-factory.h"
#include "ns3/test.h"
#include "ns3/uinteger.h"

namespace ns3
{
namespace
{

/** @ingroup tests Verify fragmented, concatenated and invalid FL frames. */
class FlFramingTest : public TestCase
{
  public:
    FlFramingTest()
        : TestCase("Decode arbitrary TCP segmentation and reject invalid frame sizes")
    {
    }

  private:
    void DoRun() override
    {
        auto bytes = EncodeFlHeader({{"type", "ROUND_MODEL"}}, 3);
        bytes.insert(bytes.end(), {3, 1, 4});
        const auto control = EncodeFlHeader({{"type", "RESULT"}}, 0);
        bytes.insert(bytes.end(), control.begin(), control.end());
        for (size_t split = 0; split <= bytes.size(); ++split)
        {
            FlFrameDecoder decoder(16);
            auto frames = decoder.Feed(std::span(bytes).first(split));
            auto tail = decoder.Feed(std::span(bytes).subspan(split));
            for (auto& frame : tail)
            {
                frames.push_back(std::move(frame));
            }
            NS_TEST_ASSERT_MSG_EQ(frames.size(), 2u, "Both frames must be decoded");
            NS_TEST_ASSERT_MSG_EQ((frames[0].payload == FlBytes{3, 1, 4}),
                                  true,
                                  "Model bytes must survive reassembly");
            NS_TEST_ASSERT_MSG_EQ(frames[1].payload.empty(), true, "Control body is empty");
        }
        for (const auto& invalid : {FlBytes{0, 0, 0, 0},
                                    FlBytes{0xff, 0xff, 0xff, 0xff},
                                    EncodeFlHeader({{"type", "UPDATE"}}, 17)})
        {
            bool rejected = false;
            try
            {
                FlFrameDecoder(16).Feed(invalid);
            }
            catch (const std::invalid_argument&)
            {
                rejected = true;
            }
            NS_TEST_ASSERT_MSG_EQ(rejected, true, "Invalid length must be rejected");
        }
    }
};

/** Canned training backend for TCP and round lifecycle tests. */
class TestBackend : public FlBackend
{
  public:
    /** @param bytes Serialized size of the test tensor. */
    explicit TestBackend(uint32_t bytes)
        : m_global(std::make_shared<const FlBytes>(bytes, 7))
    {
    }

    FlAssignment Assign(uint32_t, const std::vector<uint32_t>& ready, uint32_t) override
    {
        return {ready, m_global};
    }

    FlBytes Train(uint32_t, uint32_t vehicle, const FlBytes& model) override
    {
        inputsMatch &= model == *m_global;
        return FlBytes(model.size(), static_cast<uint8_t>(vehicle));
    }

    bool Accept(uint32_t, uint32_t vehicle, uint32_t samples, const FlBytes& update) override
    {
        ++accepts;
        return samples == vehicle + 1 && update == FlBytes(m_global->size(), vehicle);
    }

    FlJson Finish(uint32_t, bool aggregate) override
    {
        m_version += aggregate;
        return {{"model_version", m_version}};
    }

    bool inputsMatch{true}; //!< Whether every local job received the expected data.
    uint32_t accepts{0};    //!< Number of updates passed to the backend.

  private:
    std::shared_ptr<const FlBytes> m_global; //!< Global tensor sent over TCP.
    uint32_t m_version{0};                   //!< Version incremented on reaching quorum.
};

/** @ingroup tests Verify real TCP transfers with backpressure, departure and missed quorum. */
class FlTcpRoundTest : public TestCase
{
  public:
    FlTcpRoundTest()
        : TestCase("Only complete on-time TCP updates can contribute to a round")
    {
    }

  private:
    void DoRun() override
    {
        Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(4096));
        Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(8192));
        NodeContainer nodes;
        nodes.Create(3);
        InternetStackHelper internet;
        internet.Install(nodes);
        PointToPointHelper link;
        link.SetDeviceAttribute("DataRate", StringValue("20Mbps"));
        link.SetChannelAttribute("Delay", TimeValue(MilliSeconds(2)));
        Ipv4AddressHelper addresses;
        addresses.SetBase("10.0.0.0", "255.255.255.0");
        auto first = addresses.Assign(link.Install(nodes.Get(0), nodes.Get(1)));
        addresses.NewNetwork();
        addresses.Assign(link.Install(nodes.Get(0), nodes.Get(2)));
        Ipv4GlobalRoutingHelper::PopulateRoutingTables();
        const FlSettings settings{MilliSeconds(100),
                                  Seconds(1),
                                  MilliSeconds(200),
                                  MilliSeconds(800),
                                  2,
                                  2,
                                  2,
                                  32 * 1024,
                                  "test",
                                  {{1, {2, MilliSeconds(50)}}, {2, {3, MilliSeconds(50)}}}};
        TestBackend backend(settings.modelBytes);
        std::vector<FlJson> rounds;
        auto trace = [&rounds](FlJson event) {
            if (event["event"] == "round_closed")
            {
                rounds.push_back(std::move(event));
            }
        };
        auto server = CreateObject<FlServer>();
        nodes.Get(0)->AddApplication(server);
        server->Configure(5001, settings, backend, trace);
        for (uint32_t vehicle = 1; vehicle <= 2; ++vehicle)
        {
            auto client = CreateObject<FlVehicle>();
            nodes.Get(vehicle)->AddApplication(client);
            client->Configure(vehicle, first.GetAddress(0), 5001, settings, backend, trace);
            client->SetStopTime(vehicle == 1 ? Seconds(2) : MilliSeconds(1310));
        }
        Simulator::Stop(Seconds(2.1));
        Simulator::Run();
        Simulator::Destroy();
        Config::Reset();
        NS_TEST_ASSERT_MSG_EQ(rounds.size(), 2u, "Both rounds must close");
        NS_TEST_ASSERT_MSG_EQ((rounds[0]["accepted"] == FlJson::array({1, 2})),
                              true,
                              "Both trained tensors must arrive in round one");
        NS_TEST_ASSERT_MSG_EQ((rounds[1]["accepted"] == FlJson::array({1})),
                              true,
                              "The departing vehicle cannot contribute in round two");
        NS_TEST_ASSERT_MSG_EQ((rounds[1]["status"] == "skipped"), true, "Quorum is required");
        NS_TEST_ASSERT_MSG_EQ(backend.accepts, 3u, "Only valid deliveries reach the backend");
        NS_TEST_ASSERT_MSG_EQ(backend.inputsMatch, true, "Training uses the received model bytes");
    }
};

/** @ingroup tests Exercise accepted, duplicate, stale and late messages over TCP. */
class FlUpdateTest : public TestCase
{
  public:
    FlUpdateTest()
        : TestCase("Reject stale, duplicate and late updates without double counting")
    {
    }

  private:
    /** @param socket Connected vehicle socket. */
    void CheckIn(Ptr<Socket> socket)
    {
        m_stream->Send({{"type", "CHECK_IN"}, {"vehicle", 1}, {"round", m_round}, {"version", 0}});
    }

    /** @param version Global version to associate with the update. */
    void SendUpdate(uint32_t version)
    {
        m_stream->Send({{"type", "UPDATE"},
                        {"vehicle", 1},
                        {"round", m_round},
                        {"schema", "test"},
                        {"samples", 2},
                        {"version", version}},
                       std::make_shared<const FlBytes>(m_settings.modelBytes, 1));
    }

    /** @param message Message received by the test vehicle. */
    void OnFrame(FlFrame message)
    {
        if (message.header["type"] != "ROUND_MODEL")
        {
            return;
        }
        const auto version = FlUint(message.header, "version");
        if (m_round == 1)
        {
            SendUpdate(version + 1);
            SendUpdate(version);
            SendUpdate(version);
        }
        else
        {
            const auto deadline = m_settings.Open(m_round) + m_settings.deadline;
            Simulator::Schedule(deadline - Simulator::Now(),
                                &FlUpdateTest::SendUpdate,
                                this,
                                version);
        }
    }

    /** @param round Round to join through a fresh TCP connection. */
    void Join(uint32_t round)
    {
        if (m_stream)
        {
            m_stream->Close();
        }
        m_round = round;
        auto socket = Socket::CreateSocket(m_vehicle, TcpSocketFactory::GetTypeId());
        m_stream = Create<FlTcpStream>(
            socket,
            m_settings.modelBytes,
            [this](FlFrame message) { OnFrame(std::move(message)); },
            [](std::string_view) {},
            [](std::string_view, uint32_t) {});
        socket->SetConnectCallback(MakeCallback(&FlUpdateTest::CheckIn, this), {});
        socket->Connect(InetSocketAddress(m_serverAddress, 5001));
    }

    void DoRun() override
    {
        NodeContainer nodes;
        nodes.Create(2);
        m_vehicle = nodes.Get(1);
        InternetStackHelper internet;
        internet.Install(nodes);
        PointToPointHelper link;
        link.SetDeviceAttribute("DataRate", StringValue("20Mbps"));
        link.SetChannelAttribute("Delay", TimeValue(MilliSeconds(2)));
        Ipv4AddressHelper addresses;
        addresses.SetBase("10.0.0.0", "255.255.255.0");
        m_serverAddress = addresses.Assign(link.Install(nodes)).GetAddress(0);
        TestBackend backend(m_settings.modelBytes);
        std::vector<FlJson> rounds;
        std::vector<std::string> statuses;
        auto trace = [&rounds, &statuses](FlJson event) {
            if (event["event"] == "round_closed")
            {
                rounds.push_back(std::move(event));
            }
            else if (event["event"] == "update_received")
            {
                statuses.push_back(event.at("status"));
            }
        };
        auto server = CreateObject<FlServer>();
        nodes.Get(0)->AddApplication(server);
        server->Configure(5001, m_settings, backend, trace);
        for (uint32_t round = 1; round <= 2; ++round)
        {
            Simulator::Schedule(m_settings.Open(round) + MilliSeconds(20),
                                &FlUpdateTest::Join,
                                this,
                                round);
        }
        Simulator::Stop(Seconds(2.1));
        Simulator::Run();
        m_stream->Close();
        m_stream = nullptr;
        m_vehicle = nullptr;
        Simulator::Destroy();
        const auto deadline = m_settings.Open(2) + m_settings.deadline;
        NS_TEST_ASSERT_MSG_EQ(m_settings.BeforeDeadline(2, deadline - NanoSeconds(1)),
                              true,
                              "One tick before the deadline is valid");
        NS_TEST_ASSERT_MSG_EQ(m_settings.BeforeDeadline(2, deadline),
                              false,
                              "The deadline itself is invalid");
        NS_TEST_ASSERT_MSG_EQ(rounds.size(), 2u, "Both rounds close");
        NS_TEST_ASSERT_MSG_EQ(
            (statuses == std::vector<std::string>{"invalid_update", "accepted", "duplicate"}),
            true,
            "A stale or replayed frame must be rejected");
        NS_TEST_ASSERT_MSG_EQ(rounds[1]["accepted"].empty(), true, "Late data must not contribute");
        NS_TEST_ASSERT_MSG_EQ(backend.accepts, 1u, "The backend sees the update exactly once");
    }

    const FlSettings m_settings{MilliSeconds(100),
                                Seconds(1),
                                MilliSeconds(200),
                                MilliSeconds(700),
                                2,
                                1,
                                1,
                                32,
                                "test",
                                {{1, {2, MilliSeconds(10)}}}}; //!< Round fixture.
    uint32_t m_round{0};                                       //!< Round currently joined.
    Ptr<Node> m_vehicle;                                       //!< Test vehicle node.
    Ipv4Address m_serverAddress;                               //!< Server endpoint.
    Ptr<FlTcpStream> m_stream;                                 //!< Vehicle TCP session.
};

/** @ingroup tests Framing and TCP lifecycle tests for vehicular federated learning. */
class VehicularFlTestSuite : public TestSuite
{
  public:
    VehicularFlTestSuite()
        : TestSuite("vehicular-fl", Type::SYSTEM)
    {
        AddTestCase(new FlFramingTest, TestCase::Duration::QUICK);
        AddTestCase(new FlTcpRoundTest, TestCase::Duration::QUICK);
        AddTestCase(new FlUpdateTest, TestCase::Duration::QUICK);
    }
};

static VehicularFlTestSuite g_vehicularFlTestSuite; //!< Register the test suite.

} // namespace
} // namespace ns3
