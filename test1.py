from qns.simulator.simulator import Simulator
from qns.network.topology import RandomTopology
from qns.network.protocol.entanglement_distribution import EntanglementDistributionApp
from qns.network import QuantumNetwork
from qns.network.route.dijkstra import DijkstraRouteAlgorithm
from qns.network.topology.topo import ClassicTopology
import qns.utils.log as log
import logging
init_fidelity = 0.99 # the initial entanglement's fidelity
nodes_number = 5 # the number of nodes
lines_number = 7# the number of quantum channels
qchannel_delay = 0.05 # the delay of quantum channels
cchannel_delay = 0.05 # the delay of classic channels
memory_capacity = 50 # the size of quantum memories
send_rate = 10 # the send rate
decoherence_rate =0.5
requests_number = 1 # the number of sessions (SD-pairs)

# generate the simulator
s = Simulator(0, 10, accuracy=1000000)

# set the log's level
log.logger.setLevel(logging.INFO)
log.install(s)

# generate a random topology using the parameters above
# each node will install EntanglementDistributionApp for hop-by-hop entanglement distribution
#topo:返回包含QNode和QuantumChannel列表的元组,return nl, ll

topo = RandomTopology(nodes_number=nodes_number,
    lines_number=lines_number,
    qchannel_args={"delay": qchannel_delay,"decoherence_rate":decoherence_rate},
    cchannel_args={"delay": cchannel_delay},
    memory_args=[{"capacity": memory_capacity,"decoherence_rate":decoherence_rate}],
    #为每个Qnode安装协议：Qspf编写位置
    nodes_apps=[EntanglementDistributionApp(init_fidelity=init_fidelity)])

# build the network, with Dijkstra's routing algorithm
net = QuantumNetwork( topo=topo, classic_topo=ClassicTopology.All, route=DijkstraRouteAlgorithm())

# build the routing table
net.build_route()

# randomly select multiple sessions (SD-pars)
net.random_requests(requests_number, attr={"send_rate": send_rate})

# all entities in the network will install the simulator and do initiate works.
net.install(s)

# run simulation
s.run()

# count the number of successful entanglement distribution for each session
results = [req.src.apps[0].success_count for req in net.requests]
src = [req.src for req in net.requests]
dest = [req.dest for req in net.requests]
#log.monitor(src, dest)
# log the results
#log.monitor(requests_number, nodes_number, results, s.time_spend, sep=" ")
