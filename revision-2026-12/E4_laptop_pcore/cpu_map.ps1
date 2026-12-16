# E4a, P17 revision: report the P-core / E-core / SMT mapping of the logical processors
# that llama.cpp's --cpu-mask bits address on this Windows machine (TPDS R1 comment 1).
# Reads GetSystemCpuSetInformation: EfficiencyClass (higher = more performant),
# CoreIndex (physical core), LogicalProcessorIndex (bit position in group 0).
$src = @"
using System;
using System.Runtime.InteropServices;
public static class CpuSets {
  [DllImport("kernel32.dll", SetLastError=true)]
  public static extern bool GetSystemCpuSetInformation(IntPtr info, uint len, out uint retLen, IntPtr proc, uint flags);
  public static string Dump() {
    uint len = 0;
    GetSystemCpuSetInformation(IntPtr.Zero, 0, out len, IntPtr.Zero, 0);
    IntPtr buf = Marshal.AllocHGlobal((int)len);
    try {
      if (!GetSystemCpuSetInformation(buf, len, out len, IntPtr.Zero, 0)) return "ERR " + Marshal.GetLastWin32Error();
      var sb = new System.Text.StringBuilder();
      sb.AppendLine("logical,group,core_index,efficiency_class,last_level_cache,numa_node,scheduling_class");
      int off = 0;
      while (off < len) {
        int size = Marshal.ReadInt32(buf, off);
        // SYSTEM_CPU_SET_INFORMATION: Size(4) Type(4) Id(4) Group(2) LogicalProcessorIndex(1) CoreIndex(1)
        // LastLevelCacheIndex(1) NumaNodeIndex(1) EfficiencyClass(1) AllFlags(1) [SchedulingClass union 4] AllocationTag(8)
        int group = Marshal.ReadInt16(buf, off + 12);
        int lp = Marshal.ReadByte(buf, off + 14);
        int core = Marshal.ReadByte(buf, off + 15);
        int llc = Marshal.ReadByte(buf, off + 16);
        int numa = Marshal.ReadByte(buf, off + 17);
        int eff = Marshal.ReadByte(buf, off + 18);
        int sched = Marshal.ReadByte(buf, off + 20);
        sb.AppendLine(lp + "," + group + "," + core + "," + eff + "," + llc + "," + numa + "," + sched);
        off += size;
      }
      return sb.ToString();
    } finally { Marshal.FreeHGlobal(buf); }
  }
}
"@
Add-Type -TypeDefinition $src
[CpuSets]::Dump()
