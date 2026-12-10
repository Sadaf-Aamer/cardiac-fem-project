import os, sys, time, inspect
import numpy as np
import dolfinx
import cardiac_geometries
import pulse
from pulse.viscoelasticity import Viscous
from pulse.problem import Cavity, CavityControl
from pulse.cycle import CycleController, CycleParams, Windkessel, PrescribedInflow, Phase

# usage: python3 pulse_beat.py [dt_s] [t_end_s] [eta_Pa_s]
DT = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
T_END = float(sys.argv[2]) if len(sys.argv) > 2 else 0.85
ETA = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
SCALE = float(os.environ.get("SCALE", "0.0032"))
STIFF_A = float(os.environ.get("STIFF_A", "1"))
STIFF_AF = float(os.environ.get("STIFF_AF", "1"))
TAG = os.environ.get("TAG", "beat")
TA_MAX = float(os.environ.get("TA_MAX", "65"))          # kPa (my choice)
TD = float(os.environ.get("TD", "0.40"))                # s, duration of the active-tension pulse (my choice)
SHAPE = float(os.environ.get("SHAPE", "1.0"))   # Ta rise-shape exponent, 1 = symmetric sin^2 (my choice)
MMHG, ML = 133.322, 1e-6
EDP = float(os.environ.get("EDP_MMHG", "8")) * MMHG               # Pa
PAO = float(os.environ.get("PAO_MMHG", "80")) * MMHG              # initial arterial pressure, Pa
CW = float(os.environ.get("C_ML_MMHG", "1.5")) * ML / MMHG        # m3/Pa   (from memory, unverified)
RP = float(os.environ.get("RP_MMHG_S_ML", "1.0")) * MMHG / ML     # Pa s/m3 (from memory, unverified)
ZC = float(os.environ.get("ZC_MMHG_S_ML", "0.05")) * MMHG / ML    # Pa s/m3 (from memory, unverified)
FILL = float(os.environ.get("FILL_ML_S", "100")) * ML             # m3/s    (my choice)
T_ZERO, T_ED = 0.15, 0.25                                          # s: end of preload ramp, onset of systole

geo = cardiac_geometries.mesh.lv_ellipsoid(
    outdir=f"geometry_s{SCALE}", create_fibers=True, fiber_space="Quadrature_6",
    r_short_endo=7.0*SCALE, r_short_epi=10.0*SCALE, r_long_endo=17.0*SCALE,
    r_long_epi=20.0*SCALE, psize_ref=3.0*SCALE,
)
geometry = pulse.HeartGeometry.from_cardiac_geometries(geo, metadata={"quadrature_degree": 6})
mp = pulse.HolzapfelOgden.transversely_isotropic_parameters()
for k, f in (("a", STIFF_A), ("a_f", STIFF_AF)):
    mp[k] = pulse.Variable(mp[k].value * f, "kPa")
material = pulse.HolzapfelOgden(f0=geo.f0, s0=geo.s0, **mp)
Ta = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "kPa")
kw = dict(material=material, active=pulse.ActiveStress(geo.f0, activation=Ta),
          compressibility=pulse.Incompressible())
if ETA > 0 and "viscoelasticity" in inspect.signature(pulse.CardiacModel).parameters:
    kw["viscoelasticity"] = Viscous(eta=pulse.Variable(ETA, "Pa s"))
elif ETA > 0:
    print("WARNING: damping NOT attached")
model = pulse.CardiacModel(**kw)

def dirichlet_bc(V):
    facets = geo.ffun.find(geo.markers["BASE"][0])
    dofs = dolfinx.fem.locate_dofs_topological(V.sub(0), geo.mesh.topology.dim - 1, facets)
    return [dolfinx.fem.dirichletbc(0.0, dofs, V.sub(0))]

def robin(marker, **k):
    return pulse.RobinBC(value=pulse.Variable(
        dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e3)), "Pa / m"), marker=marker, **k)

bcs = pulse.BoundaryConditions(neumann=(), dirichlet=(dirichlet_bc,),
    robin=(robin(geometry.markers["BASE"][0], perpendicular=True), robin(geometry.markers["EPI"][0])))

dt_const = dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(DT))
params = pulse.DynamicProblem.default_parameters()
params["dt"] = pulse.Variable(dt_const, "s")
params["mesh_unit"] = "m"
control = CavityControl(geometry.mesh)
problem = pulse.DynamicProblem(model=model, geometry=geometry, bcs=bcs, parameters=params,
                               cavities=[Cavity(marker="ENDO", control=control)])

cp = CycleParams(t_zero=T_ZERO, preload_pressure=EDP, t_end_diastole=T_ED, p_end_diastole=EDP,
                 p_fill=EDP, period=T_ED + 0.8,
                 windkessel=Windkessel(p_init=PAO, compliance=CW, resistance=RP, characteristic_impedance=ZC),
                 filling=PrescribedInflow(rate=FILL))
ctrl = CycleController(problem, {"ENDO": cp})
ctrl.initialize(0.0)
import ufl
_msh = geometry.mesh
_X = ufl.SpatialCoordinate(_msh); _N = ufl.FacetNormal(_msh)
_F = ufl.Identity(3) + ufl.grad(problem.u); _J = ufl.det(_F)
_xo = ufl.as_vector((float(_msh.geometry.x[:, 0].max()), 0.0, 0.0))
_ds = ufl.Measure("ds", domain=_msh, subdomain_data=geo.ffun, metadata={"quadrature_degree": 6})
vform = dolfinx.fem.form(-(1.0/3.0) * ufl.dot(_X + problem.u - _xo, _J * ufl.inv(_F).T * _N) * _ds(geometry.markers["ENDO"][0]))

Xd = problem.u_space.tabulate_dof_coordinates()
assert problem.u.x.array.size == 3 * len(Xd), "unexpected dof layout"
APEX = int(np.argmin(np.linalg.norm(Xd - np.array([-20.0*SCALE, 0.0, 0.0]), axis=1)))
print("apex node:", Xd[APEX], "| a (Pa):", mp["a"].to_base_units(), " a_f (Pa):", mp["a_f"].to_base_units(),
      "| eta:", ETA, " dt:", DT, " Ta_max:", TA_MAX, " Wk C/Rp/Zc:", CW, RP, ZC, flush=True)

def Ta_of(t):
    tau = t - T_ED
    return TA_MAX * np.sin(np.pi * (tau / TD) ** SHAPE) ** 2 if 0.0 < tau < TD else 0.0

rows, last_phase = [], None
n = int(round(T_END / DT))
for k in range(1, n + 1):
    t = k * DT
    ph = int(ctrl.cycles["ENDO"].phase)
    t0 = time.perf_counter()
    Ta.assign(Ta_of(t))
    ok = ctrl.step(t, DT)
    nhalf = 0
    if not ok:
        nhalf = 1
        dt_const.value = DT / 2
        Ta.assign(Ta_of(t - DT / 2)); ok = ctrl.step(t - DT / 2, DT / 2)
        if ok:
            Ta.assign(Ta_of(t)); ok = ctrl.step(t, DT / 2)
        dt_const.value = DT
    wall = time.perf_counter() - t0
    if not ok:
        print(f"step {k} t={t:.4f}: FAILED even with a halved step; stopping", flush=True); break
    r = ctrl.records["ENDO"]
    ux = problem.u.x.array[3 * APEX] * 1e3
    ax = problem.a_old.x.array[3 * APEX]
    rows.append((t, ph, r.V * 1e6, r.P / 1e3, r.P_c / 1e3, r.Q * 1e6, Ta_of(t), ux, ax, wall, nhalf, 1e6 * dolfinx.fem.assemble_scalar(vform)))
    if ph != last_phase or k % 25 == 0:
        print(f"t={t:.3f} phase={Phase(ph).name:7s} V={r.V*1e6:7.2f} mL P={r.P/MMHG:6.1f} mmHg Pc={r.P_c/MMHG:6.1f} "
              f"Q={r.Q*1e6:7.1f} mL/s Ta={Ta_of(t):5.1f} ux={ux:7.3f} mm a={ax:8.2f} wall={wall:.2f}s halved={nhalf}", flush=True)
    last_phase = ph

np.savetxt(TAG + ".csv", np.array(rows), delimiter=",",
           header="t,phase,V_mL,P_kPa,Pc_kPa,Q_mL_s,Ta_kPa,ux_mm,ax_ms2,wall_s,nhalf,Vtrue_mL")
w = np.array([r[9] for r in rows])
print("steps run:", len(rows), "of", n, "| halved steps:", int(sum(r[10] for r in rows)),
      "| mean wall/step excl. first:", round(w[1:].mean(), 2) if len(w) > 1 else None, "s", flush=True)
