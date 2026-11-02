import os, sys, time
import numpy as np
import ufl, dolfinx
import cardiac_geometries
import pulse

SCALE = float(os.environ.get("SCALE", "0.004"))
STIFF = float(os.environ.get("STIFF", "1"))
TA_VAL = float(os.environ.get("TA", "0"))
P_MAX = float(os.environ.get("PMAX", "5"))
TAG = os.environ.get("TAG", "comp")
N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20

geo = cardiac_geometries.mesh.lv_ellipsoid(
    outdir=f"geometry_s{SCALE}", create_fibers=True, fiber_space="Quadrature_6",
    r_short_endo=7.0*SCALE, r_short_epi=10.0*SCALE, r_long_endo=17.0*SCALE,
    r_long_epi=20.0*SCALE, psize_ref=3.0*SCALE,
)
geometry = pulse.HeartGeometry.from_cardiac_geometries(geo, metadata={"quadrature_degree": 6})
mp = pulse.HolzapfelOgden.transversely_isotropic_parameters()
SF = {"a": float(os.environ.get("STIFF_A", STIFF)), "a_f": float(os.environ.get("STIFF_AF", STIFF))}
for k in ("a", "a_f"):
    mp[k] = pulse.Variable(mp[k].value * SF[k], "kPa")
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

msh = geometry.mesh
X = ufl.SpatialCoordinate(msh); N = ufl.FacetNormal(msh)
u = problem.u
F = ufl.Identity(3) + ufl.grad(u); J = ufl.det(F)
xb = float(msh.geometry.x[:, 0].max())
xo = ufl.as_vector((xb, 0.0, 0.0))
ds = ufl.Measure("ds", domain=msh, subdomain_data=geo.ffun, metadata={"quadrature_degree": 6})
vol_form = dolfinx.fem.form(-(1.0/3.0) * ufl.dot(X + u - xo, J * ufl.inv(F).T * N) * ds(geometry.markers["ENDO"][0]))
def volume_ml():
    return 1e6 * dolfinx.fem.assemble_scalar(vol_form)

Xd = problem.u_space.tabulate_dof_coordinates()
assert problem.u.x.array.size == 3 * len(Xd), "unexpected dof layout"
APEX = int(np.argmin(np.linalg.norm(Xd - np.array([-20.0*SCALE, 0.0, 0.0]), axis=1)))
a_, b_, xb_ = 17.0*SCALE, 7.0*SCALE, 5.0*SCALE
v_an = 1e6 * np.pi * b_**2 * (xb_ - xb_**3/(3*a_**2) + 2*a_/3)
print(f"stiffness a (Pa): {mp['a'].to_base_units()} Ta={TA_VAL} kPa | same mesh object: {geometry.mesh is geo.mesh} "
      f"| unloaded volume {volume_ml():.2f} mL, analytic ellipsoid {v_an:.2f} mL", flush=True)

rows = []
COUPLED = os.environ.get("COUPLED", "0") == "1"
if not COUPLED: Ta.assign(TA_VAL)
for p in np.linspace(0.0, P_MAX, N_STEPS + 1):
    traction.assign(p)
    if COUPLED: Ta.assign(TA_VAL * p / P_MAX)
    t0 = time.perf_counter()
    try:
        ok = problem.solve()
    except Exception as e:
        print(f"p={p:5.2f} kPa solve raised {type(e).__name__}"); break
    ok = True if ok is None else bool(ok)
    V = volume_ml(); ux = problem.u.x.array[3*APEX] * 1e3
    rows.append((p, V, ux))
    print(f"p={p:5.2f} kPa V={V:8.3f} mL apex_ux={ux:7.3f} mm converged={ok} wall={time.perf_counter()-t0:.2f}s", flush=True)
    if not ok: break

d = np.array(rows); C = np.gradient(d[:, 1], d[:, 0]) if len(d) > 2 else np.full(len(d), np.nan)
np.savetxt(TAG + ".csv", np.c_[d, C], delimiter=",", header="p_kPa,V_mL,apex_ux_mm,dVdP_mL_per_kPa")
print(f"V0={d[0,1]:.2f} mL, V(last)={d[-1,1]:.2f} mL, tangent compliance first/last: {C[0]:.2f} / {C[-1]:.2f} mL/kPa")
