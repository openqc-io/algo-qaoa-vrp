"""QAOA Vehicle Routing — TSP generalisation with vehicles + capacity.

Encoding (Lucas-style one-hot slots): each of V vehicles gets S consecutive
route slots; global slot m = vehicle*S + r. Qubit c*(V*S) + m <=> "customer c
is served in slot m". Requires #customers == V*S (slot-filling formulation);
malformed inputs fall back to the demo. Distance matrix row/col 0 is the
depot; customer c is matrix index c+1.

QUBO = A * sum_c (1 - sum_m x_cm)^2   (each customer in exactly one slot)
     + A * sum_m (1 - sum_c x_cm)^2   (each slot holds exactly one customer)
     + route cost: depot->slot_0 + slot_r->slot_r+1 + slot_last->depot per vehicle
     + A * capacity penalty on customer PAIRS in the same vehicle whose joint
       demand exceeds that vehicle's capacity (exact for S=2 slots/vehicle,
       the demo case; for S>2 it penalises overweight pairs only — interpret()
       always checks real loads exactly).

Runs as a VQA job: QUBO -> {Z, ZZ} Ising observable (x = (1 - Z)/2);
QAOA ansatz evolves under this cost Hamiltonian (Lightning lane, multi-start).

Inputs (all optional — `{}` runs the demo: 4 customers, 2 vehicles x 2 slots,
demands [1,2,1,2], capacities [3,3] -> 16 qubits):
  - distance_matrix:   (C+1) x (C+1) incl. depot row/col 0 (C <= 5)
  - demands:           per-customer demand list (length C)
  - vehicle_capacities: per-vehicle capacity list (length V)
  - slots_per_vehicle: S (default 2); C must equal V*S
  - num_layers:        QAOA depth p, 1..6 (default: 2)

Sandbox: no imports — pure dict/list logic only.
"""

_DEMO = {
    "distance_matrix": [
        [0.0, 2.0, 3.0, 2.0, 3.0],
        [2.0, 0.0, 1.0, 4.0, 4.0],
        [3.0, 1.0, 0.0, 4.0, 4.0],
        [2.0, 4.0, 4.0, 0.0, 1.0],
        [3.0, 4.0, 4.0, 1.0, 0.0],
    ],
    "demands": [1.0, 2.0, 1.0, 2.0],
    "vehicle_capacities": [3.0, 3.0],
    "slots_per_vehicle": 2,
}


# C customers -> C^2 qubits (slot-filling needs total slots == C) on a
# statevector VQA lane, and the QUBO build is O(C^2 * S^2 * V). build()/
# interpret() run inline in vortex-job's event loop (no timeout), so cap
# the matrix size BEFORE scanning/building anything.
_MAX_CUSTOMERS = 5  # 25 qubits; demo is 4 customers / 16 qubits


def _fail(message):
    """Abort with a descriptive server-side log line. The sandbox exposes
    no exception classes, so raise via a KeyError carrying the message
    (executor logs it; the API returns its generic failure envelope)."""
    return {}[message]


def _finite(x):
    return isinstance(x, (int, float)) and x == x and -1e300 < x < 1e300


def _num_list(raw, length):
    if (
        isinstance(raw, list) and len(raw) == length
        and all(_finite(x) for x in raw)
    ):
        return [float(x) for x in raw]
    return None


def _problem(input_data):
    """Resolve (dist, demands, caps, C, V, S, qubo, const) — demo on bad input."""
    dist = input_data.get("distance_matrix")
    if isinstance(dist, list) and len(dist) - 1 > _MAX_CUSTOMERS:
        # Valid-looking but oversize: reject loudly rather than silently
        # answering the demo problem (or hanging the event loop).
        _fail(f"vrp: {len(dist) - 1} customers needs {(len(dist) - 1) ** 2} "
              f"qubits; max supported is {_MAX_CUSTOMERS} customers")
    n_ok = isinstance(dist, list) and len(dist) >= 3 and all(
        isinstance(row, list) and len(row) == len(dist)
        and all(_finite(x) for x in row)
        for row in dist
    )
    s = input_data.get("slots_per_vehicle", 2)
    s = s if isinstance(s, int) and 1 <= s <= 4 else 2
    demands = _num_list(input_data.get("demands"), len(dist) - 1) if n_ok else None
    caps = input_data.get("vehicle_capacities")
    caps = [float(x) for x in caps] if (
        isinstance(caps, list) and caps and all(_finite(x) for x in caps)
    ) else None
    # Slot-filling formulation needs #customers == #vehicles * slots each
    if not (n_ok and demands and caps and len(dist) - 1 == len(caps) * s):
        dist = [list(r) for r in _DEMO["distance_matrix"]]
        demands = list(_DEMO["demands"])
        caps = list(_DEMO["vehicle_capacities"])
        s = _DEMO["slots_per_vehicle"]
    dist = [[float(x) for x in row] for row in dist]
    c, v = len(dist) - 1, len(caps)
    total_slots = v * s
    # Penalty must dominate any routing saving AND stay positive even for
    # (unusual but accepted) negative distances — scale on |d|, not d.
    dmax = max(max(abs(x) for x in row) for row in dist)
    a_pen = 2.0 * dmax + 1.0

    qubo, const = {}, 0.0

    def _add(p, q, coeff):
        key = (p, q) if p <= q else (q, p)
        qubo[key] = qubo.get(key, 0.0) + coeff

    def _q(cust, slot):
        return cust * total_slots + slot

    # One-hot: each customer in exactly one slot; each slot exactly one customer
    for cu in range(c):
        const += a_pen
        for m in range(total_slots):
            _add(_q(cu, m), _q(cu, m), -a_pen)
            for m2 in range(m + 1, total_slots):
                _add(_q(cu, m), _q(cu, m2), 2.0 * a_pen)
    for m in range(total_slots):
        const += a_pen
        for cu in range(c):
            _add(_q(cu, m), _q(cu, m), -a_pen)
            for cu2 in range(cu + 1, c):
                _add(_q(cu, m), _q(cu2, m), 2.0 * a_pen)
    # Route cost per vehicle: depot -> slots -> depot (customer cu = matrix cu+1)
    for k in range(v):
        first, last = k * s, k * s + s - 1
        for cu in range(c):
            _add(_q(cu, first), _q(cu, first), dist[0][cu + 1])
            _add(_q(cu, last), _q(cu, last), dist[cu + 1][0])
        for r in range(s - 1):
            for cu in range(c):
                for cu2 in range(c):
                    if cu != cu2:
                        _add(_q(cu, k * s + r), _q(cu2, k * s + r + 1), dist[cu + 1][cu2 + 1])
    # Capacity: penalise overweight customer pairs sharing a vehicle
    for k in range(v):
        for cu in range(c):
            for cu2 in range(cu + 1, c):
                if demands[cu] + demands[cu2] > caps[k]:
                    for r in range(s):
                        for r2 in range(s):
                            if r != r2:
                                _add(_q(cu, k * s + r), _q(cu2, k * s + r2), a_pen)
    return dist, demands, caps, c, v, s, qubo, const


def _qubo_to_ising(qubo, const):
    """Map QUBO (x in {0,1}) to Ising Z terms via x = (1 - Z)/2."""
    h, jj, offset = {}, {}, const
    for (a, b), q in qubo.items():
        if a == b:
            offset += q / 2.0
            h[a] = h.get(a, 0.0) - q / 2.0
        else:
            offset += q / 4.0
            h[a] = h.get(a, 0.0) - q / 4.0
            h[b] = h.get(b, 0.0) - q / 4.0
            jj[(a, b)] = jj.get((a, b), 0.0) + q / 4.0
    terms = [
        {"pauli": "Z", "qubits": [i], "coefficient": h[i]}
        for i in sorted(h) if abs(h[i]) > 1e-12
    ] + [
        {"pauli": "ZZ", "qubits": [a, b], "coefficient": jj[(a, b)]}
        for a, b in sorted(jj) if abs(jj[(a, b)]) > 1e-12
    ]
    return terms, offset


class AlgorithmTemplate:

    def build(self, input_data, ctx):
        _dist, _dem, _caps, c, v, s, qubo, const = _problem(input_data)
        terms, _offset = _qubo_to_ising(qubo, const)
        p = input_data.get("num_layers", 2)
        if not isinstance(p, int) or p < 1 or p > 6:
            p = 2
        params = []
        for layer in range(p):
            params.append(f"gamma_{layer}")
            params.append(f"beta_{layer}")
        backend = ctx.get("backend_id", "auto") if isinstance(ctx, dict) else "auto"
        return {
            "type": "vqa",
            "backend_id": backend if backend != "auto" else "openqc-noiseless",
            "provider": "openqc",
            "vqa_config": {
                "ansatz_type": "qaoa",
                "num_qubits": c * v * s,
                "parameters": params,
                "initial_params": [0.1] * (2 * p),
                "observable": {"type": "hamiltonian", "terms": terms},
                "optimizer": "ADAM",       # gradient lane -> problem-specific QAOA ansatz
                "num_starts": 3,           # non-convex landscape: keep best of 3 restarts
                "max_iterations": 120,
                "shots_per_iteration": 2048,
            },
        }

    def interpret(self, raw_result, input_data):
        dist, demands, caps, c, v, s, qubo, const = _problem(input_data)
        _terms, offset = _qubo_to_ising(qubo, const)
        total_slots = v * s

        # Sampled path (counts present): decode best sample into routes.
        counts = raw_result.get("counts") or {}
        if counts:
            nq = c * total_slots
            best_state, best_cost, best_cnt = None, None, 0
            for state, cnt in counts.items():
                st = state.replace(" ", "")
                bits = [0] * nq
                for q in range(min(nq, len(st))):
                    bits[q] = int(st[len(st) - 1 - q])
                cost = const
                for (a, b), coeff in qubo.items():
                    cost += coeff * bits[a] * (bits[b] if b != a else 1)
                if best_cost is None or cost < best_cost or (cost == best_cost and cnt > best_cnt):
                    best_state, best_cost, best_cnt = state, cost, cnt
            st = best_state.replace(" ", "")
            slot_customer, slot_violations = [], []
            for m in range(total_slots):
                custs = [
                    cu for cu in range(c)
                    if cu * total_slots + m < len(st) and st[len(st) - 1 - (cu * total_slots + m)] == "1"
                ]
                slot_customer.append(custs[0] if len(custs) == 1 else None)
                if len(custs) != 1:
                    slot_violations.append(m)
            assigned = [cu for cu in slot_customer if cu is not None]
            customer_violations = [cu for cu in range(c) if assigned.count(cu) != 1]
            routes, capacity_violations, route_cost = [], [], 0.0
            complete = len(slot_violations) == 0 and len(customer_violations) == 0
            for k in range(v):
                route = [slot_customer[k * s + r] for r in range(s)]
                routes.append(route)
                if complete:
                    load = sum(demands[cu] for cu in route)
                    if load > caps[k]:
                        capacity_violations.append({"vehicle": k, "load": load, "capacity": caps[k]})
                    stops = [0] + [cu + 1 for cu in route] + [0]
                    route_cost += sum(dist[stops[i]][stops[i + 1]] for i in range(len(stops) - 1))
            out = {
                "routes": routes,
                "valid_solution": complete and len(capacity_violations) == 0,
                "slot_violations": slot_violations,
                "customer_violations": customer_violations,
                "capacity_violations": capacity_violations,
                "sampled_qubo_cost": round(best_cost, 6),
                "num_customers": c,
                "num_vehicles": v,
            }
            if complete:
                out["total_route_cost"] = round(route_cost, 6)
            return out

        # VQA path: only the optimized expectation value is available — no
        # sample to decode, so report the cost honestly and say so.
        vr = raw_result.get("vqa_result") or raw_result
        cost = vr.get("optimal_cost")
        out = {
            "num_customers": c,
            "num_vehicles": v,
            "slots_per_vehicle": s,
            "optimal_cost": cost,
            "total_iterations": vr.get("total_iterations", 0),
            "converged": vr.get("converged"),
            "optimal_params": vr.get("optimal_params"),
            "note": (
                "expected_qubo_cost is the optimized QAOA expectation of the "
                "VRP Hamiltonian (assignment + capacity penalties + route "
                "cost). The VQA result carries no measurement sample, so no "
                "explicit routes can be decoded here."
            ),
        }
        if isinstance(cost, (int, float)):
            out["expected_qubo_cost"] = round(cost + offset, 6)
        return out
