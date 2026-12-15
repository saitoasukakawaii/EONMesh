using System;
using System.Runtime.InteropServices;
using System.Text;

namespace EonMesh.Interop;

[StructLayout(LayoutKind.Sequential)]
public struct MeshSummary
{
    public long ExteriorFaces, InterfaceFaces, WorstCell;
    public double Volume, MinMeanRatio;
}

public static class Tet4Audit
{
    private const string Library = "eonmesh_sdk";

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    private static extern uint eonmesh_abi_version();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    private static extern int eonmesh_audit_v1(
        [In] double[] xyz, long nx, [In] long[] cells, long nc,
        [In] long[] regions, long count, out MeshSummary summary,
        [Out] byte[] error, uint capacity);

    public static MeshSummary Analyze(double[] xyz, long[] cells, long[] regions)
    {
        ArgumentNullException.ThrowIfNull(xyz);
        ArgumentNullException.ThrowIfNull(cells);
        ArgumentNullException.ThrowIfNull(regions);
        if (eonmesh_abi_version() != 1)
            throw new NotSupportedException("EONMesh ABI version mismatch");
        byte[] buffer = new byte[512];
        int status = eonmesh_audit_v1(xyz, xyz.LongLength, cells, cells.LongLength,
            regions, regions.LongLength, out var result, buffer, (uint)buffer.Length);
        if (status == 0) return result;
        string error = Encoding.UTF8.GetString(buffer).TrimEnd('\0');
        if (status == 1) throw new ArgumentException(error);
        throw new InvalidOperationException(error);
    }
}
