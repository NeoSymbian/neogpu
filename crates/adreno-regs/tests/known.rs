// SPDX-License-Identifier: Apache-2.0
//! Spot checks of the generated constants against values read by hand from Mesa's XML (mesa-26.3.2).
use adreno_regs::*;

#[test]
fn type7_opcodes_match_adreno_pm4_xml() {
    assert_eq!(CP_NOP, 0x10);
    assert_eq!(CP_WAIT_FOR_IDLE, 0x26);
    assert_eq!(CP_WAIT_FOR_ME, 0x13);
    assert_eq!(CP_MEM_WRITE, 0x3d);
    assert_eq!(CP_EVENT_WRITE, 0x46);
    assert_eq!(CP_INDIRECT_BUFFER, 0x3f);
    assert_eq!(CP_SET_MARKER, 0x65);
    assert_eq!(CP_BLIT, 0x2c);
    assert_eq!(CP_TYPE4_PKT, 0x4000_0000);
    assert_eq!(CP_TYPE7_PKT, 0x7000_0000);
}

#[test]
fn a6xx_register_offsets_match_a6xx_xml() {
    assert_eq!(REG_A6XX_CP_SQE_INSTR_BASE, 0x0830);
    assert_eq!(REG_A6XX_RB_A2D_BLT_CNTL, 0x8c00);
    assert_eq!(REG_A6XX_GRAS_A2D_BLT_CNTL, 0x8400);
    assert_eq!(REG_A6XX_RB_A2D_DEST_BUFFER_BASE, 0x8c18);
    assert_eq!(REG_A6XX_TPL1_A2D_SRC_TEXTURE_INFO, 0xb4c0); // A6XX variant, not A7XX's 0xb2c0
    assert_eq!(REG_A6XX_SP_A2D_OUTPUT_INFO, 0xacc0); // A6XX variant, not A7XX's 0xa9bf
    assert_eq!(REG_A6XX_RB_CCU_CNTL, 0x8e07);
    assert_eq!(REG_A6XX_CP_SCRATCH_REG(2), 0x0885);
    assert_eq!(reg_name(0x8c00), Some("RB_A2D_BLT_CNTL"));
    assert_eq!(reg_name(0x8c19), Some("RB_A2D_DEST_BUFFER_BASE_HI"));
}

#[test]
fn enums_and_fields_match() {
    assert_eq!(PC_CCU_FLUSH_COLOR_TS, 0x1d);
    assert_eq!(CACHE_FLUSH_TS, 0x04);
    assert_eq!(FMT6_8_8_8_8_UNORM, 0x30);
    assert_eq!(FMT6_5_6_5_UNORM, 0x0e);
    assert_eq!(RM6_BLIT2DSCALE, 12);
    assert_eq!(
        A6XX_RB_A2D_BLT_CNTL_COLOR_FORMAT(FMT6_8_8_8_8_UNORM),
        0x3000
    );
    assert_eq!(A6XX_RB_A2D_BLT_CNTL_SOLID_COLOR, 1 << 7);
    assert_eq!(A6XX_GRAS_A2D_DEST_TL_Y(5), 5 << 16);
    assert_eq!(A6XX_RB_A2D_DEST_BUFFER_PITCH(4096), 64); // shr="6"
    assert_eq!(CP_EVENT_WRITE_0_TIMESTAMP, 1 << 30);
}
