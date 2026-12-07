project(
    'cortech',
    'cpp',
    'cython',
    version: '0.1',
    meson_version: '>= 1.2',
    default_options: [
        'buildtype=debugoptimized',
        'b_ndebug=if-release',
        'cpp_std=c++20',
        # let meson set appropriate flags for things it knows about
        # apply standard link-time optimizer
        'b_lto=true',
        # optimize for size (similar to setting -Os)
        'optimization=s',
        # 'b_sanitize=address'
        'cython_language=cpp',   # replaces --cplus
        'cython_version=3',      # replaces -3 (already the default in recent Meson)
    ],
)

valid_host_os = ['darwin', 'linux', 'windows']

# build equivalents
host_os = host_machine.system()             # e.g., linux, darwin, windows
host_cpu_family = host_machine.cpu_family() # e.g., x64_86
host_cpu = host_machine.cpu()               # e.g., amd64

assert(valid_host_os.contains(host_os), 'Unsupported OS')

# ==== COMPILERS ====

cpp = meson.get_compiler('cpp')
cython = meson.get_compiler('cython')

# ==== PROGRAMS ====

# GLOBAL compiler arguments

# GCC options
# warnings      https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html
# optimization  https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html

# ==== COMPILER ARGUMENTS ====

# When buildtype=debug, meson automatically sets things like -g and -Wall

# cython: .pyx -> .cpp
# cython_cpp_args = cpp.get_supported_arguments(
#     # NumPy and Boost cause various warnings. Suppress them
#     '-Wno-cpp',
#     '-Wno-nonnull',
#     '-Wno-sign-compare',
#     '-Wno-unused-value',
# )
# add_project_arguments(cython_cpp_args, language: 'cython')

# c++: .cpp -> .so
cpp_args = cpp.get_supported_arguments(
    '-frounding-math',  # Disable optimizations related to float rounding
    # '-fno-omit-frame-pointer', # use with address sanitizer
)

# if host_os == 'linux'
# elif host_os == 'darwin'
if host_os == 'windows'
    # allow large obj files
    win_args = cpp.get_supported_arguments('/bigobj')
    cpp_args += win_args
endif

add_project_arguments(cpp_args, language: 'cpp')

# Arguments for the Cython transpiler itself
add_project_arguments('--fast-fail', language: 'cython')

# ==== DEPENDENCIES ====

# Get python installation
python_module = import('python')
python = python_module.find_installation(pure: false)
python_dep = python.dependency()
# python.get_install_dir() is the dir which `subdir` is relative to, i.e.,
# .../site-packages/. Therefore
cortech_install_dir = python.get_install_dir()

# NumPy dependency
incdir_numpy = run_command(
    python,
    ['-c', 'import numpy; print(numpy.get_include())'],
    check: true,
).stdout().strip()
# set is_system/include_type to system to suppress warnings from this module
numpy_include = include_directories(incdir_numpy, is_system: true)

numpy_dep = declare_dependency(include_directories: numpy_include)
cgal_dep = dependency(
    'cgal',
    version: '>= 6.2',
    include_type: 'system',
    fallback: ['cgal', 'cgal_dep'],
)
# ceres_dep = dependency('ceres-solver', version: '>= 2.2')
# files = ['3RD-PARTY.md', 'LICENSE.txt', 'README.md']
# install_data(files, install_dir: simnibs_install_dir / 'simnibs')

subdir('cortech')
