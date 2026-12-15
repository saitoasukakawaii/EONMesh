using System;
using EonMesh.Interop;

double[] xyz = [0,0,0, 1,0,0, 0,1,0, 0,0,1, 0,0,-1];
var q = Tet4Audit.Analyze(xyz, [0,1,2,3, 0,2,1,4], [10,20]);
if (q.ExteriorFaces != 6 || q.InterfaceFaces != 1 || q.Volume != 1.0/3 ||
    q.WorstCell != 0 || q.MinMeanRatio <= 0)
    throw new Exception("Unexpected mesh summary");
try {
    Tet4Audit.Analyze(xyz, [0,1,2,8], [10]);
    throw new Exception("Invalid connectivity accepted");
} catch (ArgumentException e) when (e.Message.Contains("vertex out of range")) {
    Console.WriteLine("EONMesh ABI v1 passed");
}
