#pragma once

// add-variable-nominal-and-units: every warning about declared nominals has one category,
// pulsim.NominalWarning (a UserWarning; python/pulsim/__init__.py), so a user can filter them.

#include <pybind11/pybind11.h>

#include <string>

namespace pulsim_py {

/// Warn with pulsim.NominalWarning (UserWarning when the package is not imported: the raw
/// extension alone). The GIL must be held.
inline void warn_nominal(const std::string& msg) {
    namespace py = pybind11;
    py::object cls;
    const py::object mods = py::module_::import("sys").attr("modules");
    if (mods.contains("pulsim") && py::hasattr(mods["pulsim"], "NominalWarning")) {
        cls = mods["pulsim"].attr("NominalWarning");
    }
    if (PyErr_WarnEx(cls ? cls.ptr() : PyExc_UserWarning, msg.c_str(), 1) != 0) {
        throw py::error_already_set();
    }
}

}  // namespace pulsim_py
