import time
t0 = time.perf_counter()

import numpy as np
import dolfinx
import cardiac_geometries
import pulse

geo = cardiac_geometries.mesh.lv_ellipsoid(
    outdir="geometry",
    create_fibers=True,
    fiber_space="Quadrature_6",
)
print("mesh generated:", round(time.perf_counter() - t0, 2), "s", flush=True)

geometry = pulse.HeartGeometry.from_cardiac_geometries(geo, metadata={"quadrature_degree": 6})

material_params = pulse.HolzapfelOgden.transversely_isotropic_parameters()
material = pulse.HolzapfelOgden(f0=geo.f0, s0=geo.s0, **material_params)

Ta = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "kPa")
active_model = pulse.ActiveStress(geo.f0, activation=Ta)

comp_model = pulse.Incompressible()

model = pulse.CardiacModel(
    material=material,
    active=active_model,
    compressibility=comp_model,
)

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
        dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e3)),
        "Pa / m",
    ),
    marker=geometry.markers["EPI"][0],
)
robin_base = pulse.RobinBC(
    value=pulse.Variable(
        dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e3)),
        "Pa / m",
    ),
    marker=geometry.markers["BASE"][0],
    perpendicular=True,
)

bcs = pulse.BoundaryConditions(
    neumann=(neumann,), dirichlet=(dirichlet_bc,), robin=(robin_base, robin_epi)
)

problem = pulse.StaticProblem(
    model=model,
    geometry=geometry,
    bcs=bcs,
)
print("setup (mesh + model):", round(time.perf_counter() - t0, 2), "s", flush=True)

ts = time.perf_counter()
problem.solve()
print("initial solve:", round(time.perf_counter() - ts, 2), "s", flush=True)

vtx = dolfinx.io.VTXWriter(geometry.mesh.comm, "displacement.bp", [problem.u], engine="BP4")
vtx.write(0.0)

target_pressure = 5.0  # kPa
target_activation = 5.0  # kPa
num_steps = 5
for i, (pressure, activation) in enumerate(
    zip(np.linspace(0, target_pressure, num_steps), np.linspace(0, target_activation, num_steps))
):
    traction.assign(pressure)  # kPa
    Ta.assign(activation)  # kPa
    ts = time.perf_counter()
    problem.solve()
    print(
        f"step {i}: pressure={pressure:.2f} kPa, Ta={activation:.2f} kPa, "
        f"solve={time.perf_counter() - ts:.2f} s",
        flush=True,
    )
    vtx.write(i + 1)
vtx.close()
print("total:", round(time.perf_counter() - t0, 2), "s", flush=True)
