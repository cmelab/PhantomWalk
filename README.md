# PhantomWalk
This repository has supporting data and examples for the PhantomWalk workflow that is implemented in flowerMD. PhantomWalk is a polymer system initialization workflow that utilizes a random walk and dissipative particle dynamics as a soft push potential.

## PhantomWalk Environment

Clone this repository:

```
git clone git@github.com:cmelab/PhantomWalk.git
cd PhantomWalk
```

Set up and activate environment:

```
conda env create -f phantomwalk/conda-envs/environment.yml
conda activate phantomwalk
```
Set up a environment with signac and signac-flow:

```
conda env create -f phantomwalk/conda-envs/environment-signac.yml
conda activate phantomwalk-signac
```
**A note on GPU compatibitlity**

To install a GPU compatible version of HOOMD-blue in your environment, 
you need to manually set the CUDA version **before creating your environment**.
This is to ensure that the HOOMD build pulled from conda-forge is compatible with your CUDA version.
Your CUDA version should match the node that you will run on, not your HPC login node.
To set the CUDA version, run the following command before installing flowermd:
```
export CONDA_OVERRIDE_CUDA="[YOUR_CUDA_VERSION]"
```
**A note on gmso/mbuild speedups **

In order to install the pinned pip version in the yml files, run this command before creating your environment:
```
export PIP_FORCE_REINSTALL=1
```
## PhantomWalk Tutorials

Check out this notebook [tutorial](https://github.com/cmelab/PhantomWalk/tree/main/phantomwalk/examples/lj-phantomwalk-demo.ipynb) for how to import this workflow from flowerMD.

## Signac Workspaces

There are two signac workspaces in this repository. 

The **dpd_class_workspace** runs a class that directly sets the HOOMD DPD forcefield parameters. Use this workspace for DPD parameters sweeps.

The **xml_workspace** creates the DPD forcefield from an gmso xml file in flowerMD. This passes the forcefield through gmso parameterization before running the simulation. Use this workspace for production runs.

Data analysis of these signac workspaces is separate and can be found in these [notebooks](https://github.com/cmelab/PhantomWalk/tree/main/phantomwalk/paper/signac-analysis/).
