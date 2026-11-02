import sys, time, inspect
import numpy as np
import dolfinx
import cardiac_geometries
import pulse
from pulse.viscoelasticity import Viscous

# usage: python3 pulse_dynamic_test.py [n_steps] [dt_seconds] [eta_Pa_s]
N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
DT = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
ETA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
import os
SCALE = float(os.environ.get("SCALE", "1"))
import os
T_RAMP = float(os.environ.get("RAMP", "0.05"))
P_MAX = float(os.environ.get("PMAX", "5.0")); TA_MAX = float(os.environ.get("TAMAX", "5.0"))
SHIFT = float(os.environ.get("LOAD_SHIFT", "0"))   # s, kPa, kPa (smooth cosine ramps)

geo = cardiac_geometries.mesh.lv_ellipsoid(
    outdir=f"geometry_s{SCALE}", create_fibers=True, fiber_space="Quadrature_6",
    r_short_endo=7.0*SCALE, r_short_epi=10.0*SCALE, r_long_endo=17.0*SCALE,
    r_long_epi=20.0*SCALE, psize_ref=3.0*SCALE,
)
geometry = pulse.HeartGeometry.from_cardiac_geometries(geo, metadata={"quadrature_degree": 6})

material_params = pulse.HolzapfelOgden.transversely_isotropic_parameters()
STIFF = float(os.environ.get("STIFF", "1"))
SFD = {"a": float(os.environ.get("STIFF_A", STIFF)), "a_f": float(os.environ.get("STIFF_AF", STIFF))}
for _k in ("a", "a_f"):
    material_params[_k] = pulse.Variable(material_params[_k].value * SFD.get(_k, STIFF), "kPa")
print("stiffness a (Pa):", material_params["a"].to_base_units(), " a_f (Pa):", material_params["a_f"].to_base_units(), " ramp (s):", T_RAMP, flush=True)
material = pulse.HolzapfelOgden(f0=geo.f0, s0=geo.s0, **material_params)

Ta = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "kPa")
active_model = pulse.ActiveStress(geo.f0, activation=Ta)
comp_model = pulse.Incompressible()

model_kwargs = dict(material=material, active=active_model, compressibility=comp_model)
if ETA > 0:
    if "viscoelasticity" in inspect.signature(pulse.CardiacModel).parameters:
        model_kwargs["viscoelasticity"] = Viscous(eta=pulse.Variable(ETA, "Pa s"))
    else:
        print("WARNING: CardiacModel has no 'viscoelasticity' argument; damping NOT attached")
model = pulse.CardiacModel(**model_kwargs)

traction = pulse.Variable(
    dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "kPa"
)
neumann = pulse.NeumannBC(traction=traction, marker=geometry.markers["ENDO"][0])


def dirichlet_bc(V: dolfinx.fem.FunctionSpace):
    facets = geo.ffun.find(geo.markers["BASE"][0])
    dofs = dolfinx.fem.locate_dofs_topological(V.sub(0), geo.mesh.topology.dim - 1, facets)
    return [dolfinx.fem.dirichletbc(0.0, dofs, V.sub(0))]


robin_epi = pulse.RobinBC(
    value=pulse.Variable(
        dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e3)), "Pa / m"),
    marker=geometry.markers["EPI"][0],
)
robin_base = pulse.RobinBC(
    value=pulse.Variable(
        dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e3)), "Pa / m"),
    marker=geometry.markers["BASE"][0],
    perpendicular=True,
)
bcs = pulse.BoundaryConditions(
    neumann=(neumann,), dirichlet=(dirichlet_bc,), robin=(robin_base, robin_epi)
)

dt_const = dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(DT))
params = pulse.DynamicProblem.default_parameters()
params["dt"] = pulse.Variable(dt_const, "s")
import os; params["mesh_unit"] = os.environ.get("MESH_UNIT", "m")
problem = pulse.DynamicProblem(model=model, geometry=geometry, bcs=bcs, parameters=params)

# ---- setup facts to check before trusting any timing ----
x = geometry.mesh.geometry.x
print("mesh extent min:", np.round(x.min(axis=0), 4), " max:", np.round(x.max(axis=0), 4))
print("mesh_unit parameter:", problem.parameters.get("mesh_unit"))
print("cells:", geometry.mesh.topology.index_map(geometry.mesh.topology.dim).size_global)
print("rho:", problem.parameters["rho"], " alpha_m:", problem.parameters["alpha_m"],
      " alpha_f:", problem.parameters["alpha_f"], " dt:", DT, " eta:", ETA, flush=True)


def ramp(t, vmax):
    s = min(t / T_RAMP, 1.0)
    return vmax * 0.5 * (1 - np.cos(np.pi * s))


X = problem.u_space.tabulate_dof_coordinates()
assert problem.u.x.array.size == 3 * len(X), 'unexpected dof layout'
APEX = int(np.argmin(np.linalg.norm(X - np.array([-20.0 * SCALE, 0.0, 0.0]), axis=1)))
print('apex node coords:', X[APEX], flush=True)
apex = []
rows = []
for k in range(1, N_STEPS + 1):
    t = k * DT
    traction.assign(ramp(t - SHIFT * DT, P_MAX))
    Ta.assign(ramp(t - SHIFT * DT, TA_MAX))
    t0 = time.perf_counter()
    ok = problem.solve()
    wall = time.perf_counter() - t0
    ok = True if ok is None else bool(ok)
    u = problem.u.x.array
    a = problem.a_old.x.array   # acceleration reconstructed by pulse after the step
    apex.append((t, float(u[3 * APEX]), float(a[3 * APEX])))
    rows.append((t, wall, float(np.abs(u).max()), float(np.sqrt(np.mean(a**2))), ok))
    print(f"step {k:4d} t={t:.4f}s wall={wall:6.2f}s max|u|={rows[-1][2]:.3e} "
          f"rms|a|={rows[-1][3]:.3e} converged={ok}", flush=True)
    if not ok:
        print("Newton failed; stopping")
        break

w = np.array([r[1] for r in rows])
print("---- summary ----")
print("steps run:", len(rows), " total wall:", round(w.sum(), 1), "s")
if len(w) > 1:
    print("mean wall/step excluding step 1:", round(w[1:].mean(), 2), "s")
    print("-> ~", round(w[1:].mean() * 1000 / 60, 1), "min per 1000 steps (one 1 s beat at 1 ms)")
np.savetxt(os.environ.get("TAG", "dyn_test") + ".csv", np.array(rows, dtype=float),
           header="t,wall_s,max_u,rms_a,converged", delimiter=",")

np.savetxt(os.environ.get("TAG", "dyn_test") + "_apex.csv", np.array(apex), header="t,ux_apex,ax_apex", delimiter=",")
