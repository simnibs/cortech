python_sources = [
    '__init__.py',
    'complex.py',
    'constants.py',
    'cortex.py',
    'data.py',
    'edge.py',
    'graph.py',
    'polynomial.py',
    'sphere_utils.py',
    'surface.py',
    'surface_in_image.py',
    'utils.py',
    'visualization.py',
]
python.install_sources(python_sources, subdir: 'cortech')

aabb_tree = python.extension_module(
    'utils_cpp',
    'utils_cpp.pyx',
    dependencies: [numpy_dep],
    install: true,
    subdir: 'cortech',
)

subdir('cgal')
subdir('freesurfer')