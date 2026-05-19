from typing import Optional, Dict, Any
import gurobipy as gp
from gurobipy import GRB


def gurobi_exact_maxcut(G, time_limit_sec: Optional[float] = 30.0) -> Optional[Dict[str, Any]]:
    nodes = list(G.nodes())
    edges = list(G.edges(data=True))

    model = gp.Model("maxcut")
    model.Params.OutputFlag = 0
    if time_limit_sec is not None:
        model.Params.TimeLimit = time_limit_sec

    x = model.addVars(nodes, vtype=GRB.BINARY, name="x")
    y = {}

    for u, v, data in edges:
        y[(u, v)] = model.addVar(vtype=GRB.BINARY, name=f"y_{u}_{v}")

        model.addConstr(y[(u, v)] <= x[u] + x[v])
        model.addConstr(y[(u, v)] <= 2 - x[u] - x[v])
        model.addConstr(y[(u, v)] >= x[u] - x[v])
        model.addConstr(y[(u, v)] >= x[v] - x[u])

    model.setObjective(
        gp.quicksum(data.get("weight", 1.0) * y[(u, v)] for u, v, data in edges),
        GRB.MAXIMIZE,
    )

    model.optimize()

    if model.SolCount == 0:
        return {
            "status": model.Status,
            "objective": None,
            "bound": model.ObjBound if hasattr(model, "ObjBound") else None,
        }

    return {
        "status": model.Status,
        "objective": float(model.ObjVal),
        "bound": float(model.ObjBound),
        "gap": float(model.MIPGap) if hasattr(model, "MIPGap") else None,
    }
