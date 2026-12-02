#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Verify that the delegate imports the shared registry and can load from the wheel layout.
# Usage: check_imports_executorch_runtime.sh <readelf> <shared-object> [libexecutorch.so]
#            [expected-runpath] [manylinux-tag]

set -u
set -f
LC_ALL=C
export LC_ALL

if [ "$#" -lt 2 ] || [ "$#" -gt 5 ]; then
    echo "FATAL: expected <readelf> <shared-object> [libexecutorch.so] [expected-runpath] [manylinux-tag]" >&2
    exit 1
fi
readelf_bin="$1"
target="$2"
runtime="${3-}"
expected_runpath="${4-}"
manylinux_tag="${5-}"
editable_build=no

fail() {
    echo "FATAL: $*" >&2
    exit 1
}

# An omitted option disables its check; an empty supplied value is a caller error.
for argument in "$@"; do
    [ -n "${argument}" ] || fail "supplied arguments must not be empty"
done
if [ "$#" -ge 5 ]; then
    case "${manylinux_tag}" in
        manylinux_2_28_x86_64|manylinux_2_35_aarch64) ;;
        editable) editable_build=yes; manylinux_tag="" ;;
        *) fail "unsupported manylinux tag: ${manylinux_tag}" ;;
    esac
else
    echo "note: no manylinux tag given, so platform symbol-version checks are skipped" >&2
fi
if [ "$#" -lt 3 ]; then
    echo "note: no runtime given, so runtime export and symbol-version comparisons are skipped" >&2
fi

# auditwheel 6.8.2 manylinux-policy.json, limited to these two release architectures.
# Numeric gaps and named nodes are policy entries, not compiler-version ceilings.
policy_versions() {
    case "${manylinux_tag}" in
        manylinux_2_28_x86_64)
            cat <<'POLICY'
GLIBC 2.2.5 2.2.6 2.3 2.3.2 2.3.3 2.3.4 2.4 2.5 2.6 2.7 2.8 2.9 2.10 2.11 2.12 2.13 2.14 2.15 2.16 2.17 2.18 2.22 2.23 2.24 2.25 2.26 2.27 2.28
GLIBCXX 3.4 3.4.1 3.4.2 3.4.3 3.4.4 3.4.5 3.4.6 3.4.7 3.4.8 3.4.9 3.4.10 3.4.11 3.4.12 3.4.13 3.4.14 3.4.15 3.4.16 3.4.17 3.4.18 3.4.19 3.4.20 3.4.21 3.4.22 3.4.23 3.4.24
CXXABI 1.3 1.3.1 1.3.2 1.3.3 1.3.4 1.3.5 1.3.6 1.3.7 1.3.8 1.3.9 1.3.10 1.3.11 FLOAT128 TM_1
GCC 3.0 3.3 3.3.1 3.4 3.4.2 3.4.4 4.0.0 4.2.0 4.3.0 4.7.0 4.8.0 7.0.0
LIBATOMIC 1.0 1.1 1.2
ZLIB 1.2.0 1.2.0.2 1.2.0.8 1.2.2 1.2.2.3 1.2.2.4 1.2.3.3 1.2.3.4 1.2.3.5 1.2.5.1 1.2.5.2 1.2.7.1 1.2.9
POLICY
            ;;
        manylinux_2_35_aarch64)
            cat <<'POLICY'
GLIBC 2.0 2.17 2.18 2.22 2.23 2.24 2.25 2.26 2.27 2.28 2.29 2.30 2.31 2.32 2.33 2.34 2.35
GLIBCXX 3.4 3.4.1 3.4.2 3.4.3 3.4.4 3.4.5 3.4.6 3.4.7 3.4.8 3.4.9 3.4.10 3.4.11 3.4.12 3.4.13 3.4.14 3.4.15 3.4.16 3.4.17 3.4.18 3.4.19 3.4.20 3.4.21 3.4.22 3.4.23 3.4.24 3.4.25 3.4.26 3.4.27 3.4.28 3.4.29 3.4.30
CXXABI 1.3 1.3.1 1.3.2 1.3.3 1.3.4 1.3.5 1.3.6 1.3.7 1.3.8 1.3.9 1.3.10 1.3.11 1.3.12 1.3.13 TM_1
GCC 3.0 3.3 3.3.1 3.4 3.4.2 3.4.4 4.0.0 4.2.0 4.3.0 4.5.0 4.7.0 7.0.0 11.0
LIBATOMIC 1.0 1.1 1.2
ZLIB 1.2.0 1.2.0.2 1.2.0.8 1.2.2 1.2.2.3 1.2.2.4 1.2.3.3 1.2.3.4 1.2.3.5 1.2.5.1 1.2.5.2 1.2.7.1 1.2.9
POLICY
            ;;
    esac | awk '{ for (i = 2; i <= NF; i++) print $1 "_" $i }'
}

versions() {
    printf '%s\n' "$1" |
        grep -oE '(GLIBCXX|CXXABI|GLIBC|GCC|LIBATOMIC|ZLIB)_[A-Za-z0-9_.]+' | sort -u
}

needed_entries() {
    printf '%s\n' "$1" | sed -n 's/.*NEEDED.*\[\(.*\)\].*/\1/p'
}

# Check readelf's status before parsing; a pipeline would report the parser's status instead.
needed_of() {
    needed_dynamic=$("${readelf_bin}" -d "$1") || return 1
    needed_entries "${needed_dynamic}"
}

dyn=$("${readelf_bin}" -d "${target}") ||
    fail "could not inspect ${target} with ${readelf_bin}"
if ! printf '%s\n' "${dyn}" | grep -qE 'NEEDED.*\[libexecutorch\.so\]'; then
    fail "${target} has no DT_NEEDED on libexecutorch.so, so it would not bind to the shared backend registry"
fi
if ! printf '%s\n' "${dyn}" | grep -qE 'NEEDED.*\[libexecutorch_extension_cuda\.so\]'; then
    fail "${target} has no DT_NEEDED on libexecutorch_extension_cuda.so, so it may carry a private CUDA stream implementation"
fi
# Every library this links, checked against the set it is allowed to link. Nothing enumerated these
# before, so a link nobody intended passed in silence. libpython is the one that matters most: the
# wheel is tagged for any Python 3 because the payload has no Python ABI, and linking libpython would
# make that tag a lie while the wheel still installed everywhere.
# A lean build is the one whose own RUNPATH reaches TensorRT's lean wheel. It links libnvinfer_lean
# and neither libnvinfer nor libnvinfer_plugin; no other build links libnvinfer_lean.
runpath=$(printf '%s\n' "${dyn}" | sed -n '/RUNPATH/s/.*\[\(.*\)\].*/\1/p')
lean_build=no
case ":${runpath}:" in
    *':$ORIGIN/../../tensorrt_lean_libs:'*) lean_build=yes ;;
esac
rtx_build=no
case ":${runpath}:" in
    *':$ORIGIN/../../tensorrt_rtx_libs:'*) rtx_build=yes ;;
esac
for entry in $(needed_entries "${dyn}"); do
    case "${entry}" in
        libexecutorch.so|libexecutorch_extension_cuda.so|libexecutorch_threadpool.so) ;;
        libtensorrt_rtx.so.*)
            [ "${rtx_build}" = yes ] || fail "${target} links RTX in a standard build" ;;
        libnvinfer.so.*|libnvinfer_plugin.so.*)
            [ "${rtx_build}" = no ] || fail "${target} is an RTX build but links ${entry}"
            [ "${lean_build}" = no ] || fail "${target} is a lean build but links ${entry}" ;;
        libnvinfer_lean.so.*)
            [ "${rtx_build}" = no ] || fail "${target} is an RTX build but links ${entry}"
            [ "${lean_build}" = yes ] || fail "${target} links ${entry}, which only a lean build may link" ;;
        libcudart.so.*) ;;
        libstdc++.so.*|libc.so.*|libm.so.*|libgcc_s.so.*|libdl.so.*|librt.so.*|libpthread.so.*) ;;
        ld-linux-*.so.*|libatomic.so.*|libz.so.*) ;;
        *) fail "${target} links ${entry}, which is not one of the libraries this wheel may depend on" ;;
    esac
done

if ! printf '%s\n' "${dyn}" | grep -qE 'NEEDED.*\[libstdc\+\+\.so\.[0-9]+\]'; then
    fail "${target} has no DT_NEEDED on libstdc++, so it is not linked against the shared C++ runtime"
fi

# GNU/LLVM print parenthesized tags; elfutils prints bare tags.
if printf '%s\n' "${dyn}" | grep -qE '[[:space:]]\(?RPATH\)?[[:space:]]'; then
    fail "${target} carries DT_RPATH rather than DT_RUNPATH"
fi
[ -n "${runpath}" ] || fail "${target} carries no RUNPATH"

cuda_needed=$(needed_entries "${dyn}" | grep -E '^libcudart\.so\.' | sort -u)
if [ -n "${cuda_needed}" ]; then
    case "${cuda_needed}" in
        libcudart.so.13) ;;
        *) fail "${target} needs ${cuda_needed}, but this delegate requires CUDA 13" ;;
    esac
    case ":${runpath}:" in
        *':$ORIGIN/../../nvidia/cu13/lib:'*) ;;
        *) fail "${target} needs ${cuda_needed}, but the RUNPATH carries no nvidia/cu13/lib" ;;
    esac
fi

if [ "$#" -ge 4 ]; then
    if [ "${runpath}" != "${expected_runpath}" ]; then
        fail "${target} carries a RUNPATH the build did not ask for:
  expected: ${expected_runpath}
  actual:   ${runpath}"
    fi
elif ! printf '%s\n' "${runpath}" | tr ':' '\n' | grep -Fxq '$ORIGIN/../../executorch/lib'; then
    fail "${target} has a RUNPATH but not \$ORIGIN/../../executorch/lib"
fi
# An empty field is the loader's working directory, and grep -v keeps it while the command
# substitution then strips it back to nothing, so it has to be named before the test.
absolute=$(printf '%s\n' "${runpath}" | tr ':' '\n' |
    sed 's/^$/(empty, so the loader would search the working directory)/' |
    grep -v '^\$ORIGIN\(/\|$\)' || true)
if [ "${editable_build}" = yes ]; then
    # A checkout is not beside its dependency wheels. Only the explicit local
    # policy may name their absolute directories; empty or cwd-relative entries
    # remain invalid, and expected_runpath above still checks the complete list.
    absolute=$(printf '%s\n' "${absolute}" | grep -v '^/' || true)
fi
if [ -n "${absolute}" ]; then
    fail "${target} carries RUNPATH entries that are not relative to the artifact:
${absolute}"
fi

# Unversioned C++ helpers evade the version-node check and must come from libstdc++_nonshared.a.
dyn_syms=$("${readelf_bin}" --dyn-syms -W "${target}") ||
    fail "could not read the dynamic symbols of ${target} with ${readelf_bin}"
# Undefined and unversioned is the whole condition; the symbol's type is not part of it. Selecting
# FUNC and OBJECT dropped the TLS entries that real libraries do carry, and would drop NOTYPE from
# any toolchain that emits it, which are exactly the symbols being hunted.
unversioned_cxx=$(printf '%s\n' "${dyn_syms}" |
    awk '($7 == "UND" || $7 == "UNDEF") && $8 !~ /@/ && $8 ~ /^(_ZNSt|_ZNKSt|_ZSt|_ZTVNSt|_ZTINSt|_ZN9__gnu_cxx|_ZTVN9__gnu_cxx|_ZTIN9__gnu_cxx)/ { print $8 }')
if [ -n "${unversioned_cxx}" ]; then
    fail "${target} has unversioned undefined C++ runtime symbols:
${unversioned_cxx}"
fi

# A second exception and locale implementation, absorbed from libstdc++.a, is preferred over the
# shared runtime by everything loaded beside it, which the DT_NEEDED entry above cannot see. Only
# libstdc++'s own translation units define these three families.
own_cxx_runtime=$(printf '%s\n' "${dyn_syms}" |
    awk '($5 == "GLOBAL" || $5 == "WEAK") && $7 != "UND" && $7 != "UNDEF" { print $8 }' |
    sed 's/@.*//' |
    grep -E '^(__cxa_(throw|rethrow|begin_catch|end_catch|allocate_exception|free_exception)$|_ZTVN10__cxxabiv1|_ZNS[tK]?6locale)')
if [ -n "${own_cxx_runtime}" ]; then
    fail "${target} defines $(printf '%s\n' "${own_cxx_runtime}" | wc -l) libstdc++ symbols of its own, so it carries a second C++ runtime:
$(printf '%s\n' "${own_cxx_runtime}" | head -20)"
fi

syms=$("${readelf_bin}" -Ws "${target}") ||
    fail "could not read the symbols of ${target}"
register_backend='_ZN10executorch7runtime16register_backendERKNS0_7BackendE'
if ! printf '%s\n' "${syms}" | grep -q "${register_backend}"; then
    fail "${target} does not reference register_backend at all, so it registers no backend"
fi
if printf '%s\n' "${syms}" | grep "${register_backend}" | grep -qvE '[[:space:]]UND(EF)?[[:space:]]'; then
    fail "${target} defines register_backend instead of importing it, so it would register into a private registry"
fi
# The Python package refuses to import unless it can ask the delegate whether it owns the
# registration, so a build that dropped this export publishes looking fine and then tells every user
# to reinstall, which cannot help them.
owns_registration='torch_tensorrt_owns_executorch_registration'
if ! printf '%s\n' "${syms}" |
    grep -qE "(GLOBAL|WEAK)[[:space:]]+DEFAULT[[:space:]]+[0-9]+[[:space:]]+${owns_registration}$"; then
    fail "${target} does not export ${owns_registration}, so the Python package cannot tell whether this delegate owns its registration"
fi

if [ "$#" -ge 3 ]; then
    [ -f "${runtime}" ] || fail "cannot compare symbol versions: ${runtime} does not exist"
    target_versions=$("${readelf_bin}" -V "${target}") ||
        fail "could not read symbol versions of ${target} with ${readelf_bin}"
    if ! versions "${target_versions}" | grep -q '^CXXABI_[0-9]'; then
        fail "${target} declares no CXXABI requirement, so it is under-linked or symbol versions could not be read"
    fi

    runtime_syms=$("${readelf_bin}" -Ws "${runtime}") ||
        fail "cannot read the symbol table of ${runtime}"
    if ! printf '%s\n' "${runtime_syms}" |
        grep -qE "(GLOBAL|WEAK)[[:space:]]+DEFAULT[[:space:]]+[0-9]+[[:space:]]+${register_backend}$"; then
        fail "${runtime} does not export ${register_backend}, which ${target} imports"
    fi

    runtime_dir=$(dirname "${runtime}")
    # executorch.runtime imports portable_lib, which loads _C and its kernel/backend dependencies.
    # Include that graph, but not unrelated sibling libraries that could widen the untagged check.
    set +f
    set -- "${runtime_dir}"/../extension/pybindings/_C.*.so
    set -f
    pybindings="$1"
    [ -f "${pybindings}" ] || fail "could not find the pybindings extension under ${runtime_dir}/../extension/pybindings/"
    target_needed=$(needed_entries "${dyn}")
    pybindings_needed=$(needed_of "${pybindings}") || fail "could not read dependencies of ${pybindings}"
    worklist="$(basename "${runtime}")
${target_needed}
${pybindings_needed}"
    closure=""
    runtime_versions=""
    while [ -n "${worklist}" ]; do
        name=$(printf '%s\n' "${worklist}" | head -1)
        worklist=$(printf '%s\n' "${worklist}" | tail -n +2)
        [ -n "${name}" ] || continue
        case " ${closure} " in
            *" ${name} "*) continue ;;
        esac
        closure="${closure} ${name}"
        sibling="${runtime_dir}/${name}"
        [ -f "${sibling}" ] || continue
        [ "${sibling}" = "${target}" ] && continue
        sibling_needed=$(needed_of "${sibling}") || fail "could not read dependencies of ${sibling}"
        sibling_versions=$("${readelf_bin}" -V "${sibling}") || fail "could not read symbol versions of ${sibling}"
        worklist="${worklist}
${sibling_needed}"
        runtime_versions="${runtime_versions}
${sibling_versions}"
    done

    if ! printf '%s\n' "${runtime_versions}" | grep -q '[^[:space:]]'; then
        fail "could not read symbol versions beside ${runtime} with ${readelf_bin}"
    fi

    if [ -n "${manylinux_tag}" ]; then
        allowed=$(policy_versions)
        # Collect every violation before failing, and sort them by version rather than as text, so the
        # message names the highest one. Failing on whichever happened to sort first left the worst
        # requirement hidden behind a lesser one and sent a reader after the wrong cause.
        disallowed=""
        for node in $(versions "${target_versions}"); do
            printf '%s\n' "${allowed}" | grep -Fxq "${node}" ||
                disallowed="${disallowed}${node}
"
        done
        if printf '%s' "${disallowed}" | grep -q '[^[:space:]]'; then
            worst=$(printf '%s\n' "${disallowed}" | grep '[^[:space:]]' | sort -t_ -k2 -V | tail -1)
            # Name the symbols that need it. Without this the message says a version is too new but
            # not which code reached for it, which is the only part a reader can act on.
            culprits=$("${readelf_bin}" -sW "${target}" 2>/dev/null |
                awk -v v="@${worst}" '$0 ~ v { print $8 }' |
                sed "s/@@*${worst}//" | sort -u | head -3 | tr '\n' ' ')
            fail "${target} requires ${worst}, which ${manylinux_tag} does not allow (auditwheel 6.8.2).
Symbols needing it: ${culprits:-unknown}.
All disallowed: $(printf '%s' "${disallowed}" | grep '[^[:space:]]' | sort -t_ -k2 -V | tr '\n' ' ')
This is the compiler, not the code: a newer C++ runtime stamps a version the wheel tag promises not to
need, so a user on an older system would fail to load it. Build in the release container, whose
toolchain is old enough, or with an older compiler here. There is no override, because a wheel that
skips this check breaks at load time instead of at build time."
        fi
    else
        # Without a platform tag, retain the conservative named-node comparison only.
        for node in $(versions "${target_versions}" | grep -E '_[A-Z][A-Z0-9_]*$'); do
            versions "${runtime_versions}" | grep -Fxq "${node}" ||
                fail "${target} requires symbol versions absent from the runtime dependency closure: ${node}"
        done
    fi
fi

exit 0
