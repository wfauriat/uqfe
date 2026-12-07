"""Meshes: container with string boundary tags and exact curves, DistMesh-style mesher, verification meshes."""

from ufe.mesh.core import Circle, Mesh, MeshError
from ufe.mesh.distmesh import distmesh_channel, min_angles, sdf_channel, size_channel
from ufe.mesh.simple import annulus, rectangle

__all__ = ["Circle", "Mesh", "MeshError", "annulus", "distmesh_channel", "min_angles", "rectangle",
           "sdf_channel", "size_channel"]
