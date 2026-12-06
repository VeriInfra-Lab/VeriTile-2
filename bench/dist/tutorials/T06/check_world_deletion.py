"""Check the four-rank T06 host order with just its last world rendezvous erased."""
from graphlib import CycleError, TopologicalSorter

from check_host_schedule import HERE, Recorder


def erase_final_world(source):
    # Preserve lines so both runs use the pinned recorder's source locations.
    call = '    nvshmem_barrier_all_on_stream(stream)'
    assert source.splitlines().count(call) == 1
    return source.replace('\n' + call + '\n', '\n    pass\n')


def order_of(events):
    """Order stream operations by per-stream FIFO, joins of recorded prefixes, and rendezvous."""
    graph = {}
    for rank, trace in enumerate(events):
        last = {}
        for index, (line, iteration, stream, op, *args) in enumerate(trace):
            if op == 'world':
                point = ('world', line, iteration)
            elif op == 'k11':
                point = ('node', rank // 2, line, iteration)
            else:
                point = (rank, index)
            deps = graph.setdefault(point, set())
            if stream in last:
                deps.add(last[stream])
            if op == 'join' and args[0] in last:
                deps.add(last[args[0]])
            last[stream] = point
    return graph


def permits(graph, edges):
    """Check whether all the requested precedences fit one full host order."""
    constrained = {node: set(deps) for node, deps in graph.items()}
    for before, after in edges:
        constrained[after].add(before)
    try:
        sequence = list(TopologicalSorter(constrained).static_order())
    except CycleError:
        return False
    position = {event: i for i, event in enumerate(sequence)}
    assert all(position[pre] < position[node] for node, deps in constrained.items() for pre in deps)
    return True


def check(source, reducers):
    mutant = erase_final_world(source)
    for tma in (False, True):
        before = [Recorder(r, tma).capture(source, reducers) for r in range(4)]
        after = [Recorder(r, tma).capture(mutant, reducers) for r in range(4)]
        for real, erased in zip(before, after):
            barrier = (398, 0, 0, 'world')
            assert real.count(barrier) == 1
            assert erased == [event for event in real if event != barrier]
        for traces, expected in ((before, False), (after, True)):
            graph = order_of(traces)
            list(TopologicalSorter(graph).static_order())
            puts = [next((r, i) for i, op in enumerate(trace) if op[3] == 'put')
                    for r, trace in enumerate(traces)]
            for rank, trace in enumerate(traces):
                (pi, put), = [(i, e) for i, e in enumerate(trace) if e[3] == 'put']
                region, target, offset = put[5].split('/')
                assert (region, int(target), int(offset), put[6]) == ('p2p', (rank + 2) % 4, rank // 2, 2)
                peer = int(target)
                (ri, read), = [(i, e) for i, e in enumerate(traces[peer]) if e[0] == 406]
                assert read[3:6] == ('reduce', f'p2p/{peer}/0', f'output/{peer}/0')
                read = (peer, ri)
                assert permits(graph, [(read, (rank, pi))]) == expected
                # The signed suffix completes the receiver's own put first, then the sender's.
                # The two other ranks have not submitted their K12 by the receiver's read.
                edges = [(puts[peer], puts[rank]), (puts[rank], read)]
                edges.extend((read, puts[r]) for r in range(4) if r not in (rank, peer))
                assert permits(graph, edges) == expected


if __name__ == '__main__':
    check((HERE / '06-inter-node-reduce-scatter-fixed.py').read_text(),
          (HERE / 'reduce_scatter_final.py').read_text())
    print('T06: all four peer routes and both readers permit reader-before-put only after deleting line 398')
