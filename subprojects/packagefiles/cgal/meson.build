project('cgal', 'cpp', version: '6.2')

cpp = meson.get_compiler('cpp')

boost_dep = dependency('boost', version: '>= 1.74')
eigen_dep = dependency('eigen3', version: '>= 3.3.4')

# Some distributions ship no gmp.pc/mpfr.pc
gmp_dep = dependency('gmp', required: false)
if gmp_dep.found()
    # mpfr.pc links -lgmp without GMP's libdir, which breaks when the two live
    # in separate prefixes (Homebrew)
    gmp_libdir = gmp_dep.get_variable(pkgconfig: 'libdir', default_value: '')
    if gmp_libdir != '' and cpp.get_argument_syntax() != 'msvc'
        gmp_dep = declare_dependency(
            dependencies: gmp_dep,
            link_args: ['-L' + gmp_libdir],
        )
    endif
else
    assert(cpp.has_header('gmp.h'), 'GMP headers not found (install gmp-devel/libgmp-dev)')
    gmp_dep = cpp.find_library('gmp')
endif

mpfr_dep = dependency('mpfr', required: false)
if not mpfr_dep.found()
    assert(cpp.has_header('mpfr.h'), 'MPFR headers not found (install mpfr-devel/libmpfr-dev)')
    mpfr_dep = cpp.find_library('mpfr')
endif

cgal_dep = declare_dependency(
    include_directories: include_directories('include'),
    compile_args: ['-DCGAL_USE_GMP=1', '-DCGAL_USE_MPFR=1'],
    dependencies: [boost_dep, eigen_dep, gmp_dep, mpfr_dep],
)
