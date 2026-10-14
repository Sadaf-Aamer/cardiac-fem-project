from mpi4py import MPI
from dolfinx import mesh, fem
import dolfinx.fem.petsc
import ufl
import numpy as np

msh = mesh.create_unit_square(MPI.COMM_WORLD, 16, 16)
V = fem.functionspace(msh, ("Lagrange", 1))

u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
f = fem.Constant(msh, 1.0)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = f * v * ufl.dx

facets = mesh.locate_entities_boundary(msh, 1, lambda x: np.full(x.shape[1], True))
dofs = fem.locate_dofs_topological(V, 1, facets)
bc = fem.dirichletbc(0.0, dofs, V)

problem = dolfinx.fem.petsc.LinearProblem(
    a, L, bcs=[bc],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="smoke_",
)
uh = problem.solve()
print("Poisson solve OK, max u =", uh.x.array.max())