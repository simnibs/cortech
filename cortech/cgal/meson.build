cgal_dir = 'cortech' / 'cgal'

python_sources = [
    '__init__.py',
]
python.install_sources(python_sources, subdir: cgal_dir)

cpp_cgal_macros = [
    '-DCGAL_EIGEN3_ENABLED'#, '-DCGAL_PMP_USE_CERES_SOLVER'
]
# PMP area smoothing needs this
# -DCGAL_PMP_USE_CERES_SOLVER

# the current source (and build) dir is included by default; for header files
# and source files
cgal_helpers_dep = declare_dependency(
    # include_directories: include_directories('.'),
sources: 'cgal_helpers.cpp',
)

graph_aux = python.extension_module(
    'graph_aux',
    'graph_aux.pyx',
    # cpp_args: [cpp_cgal_macros],
    # dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    dependencies: [numpy_dep],
    install: true,
    subdir: cgal_dir,
)


aabb_tree = python.extension_module(
    'aabb_tree',
    'aabb_tree.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

alpha_wrap_3 = python.extension_module(
    'alpha_wrap_3',
    'alpha_wrap_3.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

boost_graph = python.extension_module(
    'boost_graph',
    'boost_graph.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep], # ceres_dep
    install: true,
    subdir: cgal_dir,
)

# constrained_triangulations = python.extension_module(
#     'constrained_triangulations',
#     'constrained_triangulations.pyx',
#     cpp_args: [cpp_cgal_macros],
#     dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
#     install: true,
#     subdir: cgal_dir,
# )

optimal_bounding_box = python.extension_module(
    'optimal_bounding_box',
    'optimal_bounding_box.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

convex_hull_3 = python.extension_module(
    'convex_hull_3',
    'convex_hull_3.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

mesh_3 = python.extension_module(
    'mesh_3',
    'mesh_3.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

pmp = python.extension_module(
    'polygon_mesh_processing',
    'polygon_mesh_processing.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep], # ceres_dep
    install: true,
    subdir: cgal_dir,
)

ss = python.extension_module(
    'surface_mesh_segmentation',
    'surface_mesh_segmentation.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

sms = python.extension_module(
    'surface_mesh_simplification',
    'surface_mesh_simplification.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

sms = python.extension_module(
    'surface_mesh_skeletonization',
    'surface_mesh_skeletonization.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)

tetrahedral_remeshing = python.extension_module(
    'tetrahedral_remeshing',
    'tetrahedral_remeshing.pyx',
    cpp_args: [cpp_cgal_macros],
    dependencies: [numpy_dep, cgal_dep, cgal_helpers_dep],
    install: true,
    subdir: cgal_dir,
)
