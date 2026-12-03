#!/usr/bin/env python
"""Initialize the data space for the XML-forcefield (Bead_Spring_DPD) project.

NOTE: Bead_Spring_DPD() is a fixed GMSO XML forcefield with no constructor
kwargs, so A/gamma/bond_k/bond_r0 are NOT swept as statepoint parameters
here -- they have no effect on Bead_Spring_DPD(). Fixed reference values are
recorded once per job in job.doc.requested_dpd_params purely for
cross-referencing against dpd_project (flowermd.library.DPD), where these
same values ARE swept and ARE functionally applied.
"""

import signac
import logging
from collections import OrderedDict
from itertools import product

def get_parameters():
    parameters = OrderedDict()
    parameters["num_mols"] = [10]
    parameters["lengths"] = [5]
    parameters["density"] = [(0.85, 1.125, 1.15, 1.175, 1.2, 1.3, 1.4)]
    parameters["r_cut"] = [1.01]
    parameters["kT"] = [1.0]
    parameters["seed"] = [(15,20)]
    parameters["gsd_write_freq"] = [1000]
    parameters["log_write_freq"] = [100]
    parameters["dpd_steps"] = [500]
    parameters["fire_steps"] = [100]
    parameters["write_at_start"] = [False]
    parameters["nlist_buffer"] = [0.2]
    parameters["bond_r0"] = [1.0]

    return list(parameters.keys()), list(product(*parameters.values()))


def main():
    project = signac.init_project()
    param_names, param_combinations = get_parameters()

    for params in param_combinations:
        statepoint = dict(zip(param_names, params))
        job = project.open_job(statepoint)
        job.init()
        job.doc.setdefault("sampled", False)
        job.doc.setdefault("runs", 0)
        job.doc.setdefault("ref_values", {})
        job.doc.setdefault("forcefield_type", "Bead_Spring_DPD_xml")
        job.doc.setdefault("density", [])
        job.doc.setdefault("mean_total_time", [])
        job.doc.setdefault("std_total_time", [])
        job.doc.setdefault("mean_mbuild_time", [])
        job.doc.setdefault("std_mbuild_time",[])
        job.doc.setdefault("mean_gmso_time", [])
        job.doc.setdefault("std_gmso_time", [])
        job.doc.setdefault("mean_sim_time", [])
        job.doc.setdefault("std_sim_time", [])
        job.doc.setdefault("mean_closest_particle", [])
        job.doc.setdefault("std_closest_particle", [])
        job.doc.setdefault("all_success", [])

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
