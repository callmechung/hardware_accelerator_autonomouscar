# save_milestone.tcl - copy .bit/.hwh/.tcl (+ reports) of one block design into the repo
# Usage (Tcl Console, project dma_loopback_lab open):
#   source D:/autocar/fpga_ip/vivado/save_milestone.tcl
#   save_milestone nms_loopback
proc save_milestone {bd {dst D:/autocar/fpga_ip/vivado} {rpt D:/autocar/fpga_ip/build/reports}} {
    # 1. Right design?
    set top [get_property top [current_fileset]]
    if {$top ne "${bd}_wrapper"} {
        puts "ERROR: top = $top, khong phai ${bd}_wrapper. Dung lai."
        return
    }
    # 2. Bitstream finished and timing met?
    set run [get_runs impl_1]
    set st  [get_property STATUS $run]
    set wns [get_property STATS.WNS $run]
    set whs [get_property STATS.WHS $run]
    puts "impl_1: $st | WNS = $wns | WHS = $whs"
    if {![string match "*write_bitstream Complete*" $st]} {
        puts "ERROR: bitstream chua xong. Dung lai."
        return
    }
    if {$wns < 0 || $whs < 0} {
        puts "ERROR: timing chua dat (WNS hoac WHS am). Khong chep."
        return
    }
    # 3. Copy .bit and .hwh (same base name, same build)
    set bit [file join [get_property DIRECTORY $run] ${bd}_wrapper.bit]
    set hwh [lindex [get_files -all -quiet */hw_handoff/${bd}.hwh] 0]
    if {![file exists $bit] || $hwh eq ""} {
        puts "ERROR: khong tim thay bit ($bit) hoac hwh."
        return
    }
    file copy -force $bit $dst/${bd}.bit
    file copy -force $hwh $dst/${bd}.hwh
    # 4. Block design Tcl (layout included)
    open_bd_design [get_files */${bd}.bd]
    current_bd_design $bd
    write_bd_tcl -force -include_layout $dst/${bd}.tcl
    # 5. Reports for the doc (build/ is not committed)
    file mkdir $rpt
    open_run impl_1
    report_timing_summary -file $rpt/${bd}_timing.rpt
    report_utilization -hierarchical -file $rpt/${bd}_util.rpt
    puts "OK: $dst/${bd}.bit, .hwh, .tcl; reports in $rpt"
}
