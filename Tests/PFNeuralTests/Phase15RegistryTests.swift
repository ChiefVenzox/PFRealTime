import XCTest
import PFCore
import PFNeural

final class Phase15RegistryTests: XCTestCase {
    func testArchitectureRegistryConfigIDsAndParameters() {
        for config in PFRTConfigID.allCases {
            XCTAssertGreaterThan(config.verifiedParameters, 100_000, "Every config must exceed 100k parameters")
            XCTAssertFalse(config.architectureFamily.isEmpty, "Architecture family must be defined")
        }

        // Verify the historical discrepancies explicitly
        XCTAssertNotEqual(PFRTConfigID.pfrt1M_rnn_deep.verifiedParameters, PFRTConfigID.pfrt1M_parallel_wide.verifiedParameters)
        XCTAssertEqual(PFRTConfigID.pfrt1M_rnn_deep.verifiedParameters, 1_031_784)
        XCTAssertEqual(PFRTConfigID.pfrt1M_parallel_wide.verifiedParameters, 1_034_248)

        XCTAssertNotEqual(PFRTConfigID.pfrt10M_parallel_single.verifiedParameters, PFRTConfigID.pfrt10M_parallel_multi.verifiedParameters)
        XCTAssertEqual(PFRTConfigID.pfrt10M_parallel_single.verifiedParameters, 9_470_728)
        XCTAssertEqual(PFRTConfigID.pfrt10M_parallel_multi.verifiedParameters, 10_299_656)

        XCTAssertNotEqual(PFRTConfigID.pfrt50M_parallel_single.verifiedParameters, PFRTConfigID.pfrt50M_parallel_multi.verifiedParameters)
        XCTAssertEqual(PFRTConfigID.pfrt50M_parallel_single.verifiedParameters, 46_803_208)
        XCTAssertEqual(PFRTConfigID.pfrt50M_parallel_multi.verifiedParameters, 50_927_880)

        // Verify validation logic
        XCTAssertTrue(ArchitectureRegistry.validate(configID: .pfrt500M_parallel, actualParameterCount: 510_778_632))
        XCTAssertFalse(ArchitectureRegistry.validate(configID: .pfrt500M_parallel, actualParameterCount: 500_000_000))
    }
}
