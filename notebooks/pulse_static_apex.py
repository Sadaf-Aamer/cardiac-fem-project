import os, sys, time
import numpy as np
import dolfinx
import cardiac_geometries
import pulse

SCALE = float(os.environ.get("SCALE", "0.004"))
STIFF = float(os.environ.get("STIFF", "1"))
P_MAX, TA_MAX = 5.0, 5.0
N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5

geo = cardiac_geometries.mesh.lv_ellipsoid(
    outdir=f"geometry_s{SCALE}", create_fibers=True, fiber_space="Quadrature_6",
    r_short_endo=7.0*SCALE, r_short_epi=10.0*SCALE, r_long_endo=17.0*SCALE,
    r_long_epi=20.0*SCALE, psize_ref=3.0*SCALE,
)
geometry = pulse.HeartGeometry.from_cardiac_geometries(geo, metadata={"quadrature_degree": 6})
mp = pulse.HolzapfelOgden.transversely_isotropic_parameters()
for k in ("a", "a_f"):
    mp[k] = pulse.Variable(mp[k].value * STIFF, "kPa")
material = pulse.HolzapfelOgden(f0=geo.f0, s0=geo.s0, **mp)
Ta = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "kPa")
model = pulse.CardiacModel(material=material, active=pulse.ActiveStress(geo.f0, activation=Ta),
                           compressibility=pulse.Incompressible())
traction = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "kPa")
neumann = pulse.NeumannBC(traction=traction, marker=geometry.markers["ENDO"][0])

def dirichlet_bc(V):
    facets = geo.ffun.find(geo.markers["BASE"][0])
    dofs = dolfinx.fem.locate_dofs_topological(V.sub(0), geo.mesh.topology.dim - 1, facets)
    return [dolfinx.fem.dirichletbc(0.0, dofs, V.sub(0))]

def robin(marker, **kw):
    return pulse.RobinBC(value=pulse.Variable(
        dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e3)), "Pa / m"), marker=marker, **kw)

bcs = pulse.BoundaryConditions(neumann=(neumann,), dirichlet=(dirichlet_bc,),
    robin=(robin(geometry.markers["BASE"][0], perpendicular=True), robin(geometry.markers["EPI"][0])))
problem = pulse.StaticProblem(model=model, geometry=geometry, bcs=bcs)
X = problem.u_space.tabulate_dof_coordinates()
assert problem.u.x.array.size == 3 * len(X), "unexpected dof layout"
APEX = int(np.argmin(np.linalg.norm(X - np.array([-20.0 * SCALE, 0.0, 0.0]), axis=1)))
print("stiffness a (Pa):", mp["a"].to_base_units(), " apex node:", X[APEX], flush=True)
problem.solve()
for i, (p, ta) in enumerate(zip(np.linspace(0, P_MAX, N_STEPS), np.linspace(0, TA_MAX, N_STEPS))):
    traction.assign(p); Ta.assign(ta)
    t0 = time.perf_counter(); problem.solve()
    print(f"load {i}: p={p:.2f} kPa Ta={ta:.2f} kPa apex_ux={problem.u.x.array[3*APEX]*1e3:.3f} mm "
          f"max|u|={np.abs(problem.u.x.array).max()*1e3:.3f} mm wall={time.perf_counter()-t0:.2f}s", flush=True)
