"""Where the method names sit in the small Fig. 2 scatter panels (S1, S4): (methods, x, y[, ha, layout]) in data
units, one entry per label; methods that share a position are written in one label."""

S1 = {
    "AMI": [(("Pseudobulk-XGB",), 0.03, 0.5), (("MrVI-z",), 0.03, 0.1), (("CloudPred",), 0.17, 0.22, "center"),
            (("FloREN-softmax",), 0.30, 0.42, "center"), (("PULSAR-pbmc",), 0.50, 0.13, "center"),
            (("SampleCLR-sup",), 0.58, 0.30, "center"),
            (("scFeatures", "GloScope", "SampleCLR-unsup", "FloREN-ssl"), 0.86, 0.47, "center"),
            (("Pseudobulk", "PULSAR-aligned", "MrVI-u"), 0.13, -0.06, "left", "inline")],
    "ASW": [(("Pseudobulk-XGB",), -0.01, 0.52),
            (("CloudPred", "MrVI-z", "Pseudobulk", "scFeatures", "PULSAR-aligned", "MrVI-u"), 0.47, 0.72),
            (("PULSAR-pbmc", "FloREN-softmax", "SampleCLR-sup"), 0.47, 0.31),
            (("FloREN-ssl", "SampleCLR-unsup", "GloScope"), 0.66, 0.10)],
}

S4 = {
    "AMI": [(("FloREN-ssl",), 0.40, 0.99), (("CloudPred", "FloREN-softmax"), 0.40, 0.91),
            (("SampleCLR-sup",), 0.40, 0.83), (("GloScope", "Pseudobulk"), 0.40, 0.75),
            (("SampleCLR-unsup",), 0.30, 0.62), (("Pseudobulk-XGB",), 0.05, 0.875), (("MrVI-z",), 0.05, 0.60),
            (("scFeatures",), 0.05, 0.175), (("PULSAR-pbmc",), 0.33, 0.12), (("PULSAR-aligned",), 0.16, 0.045),
            (("MrVI-u",), 0.05, -0.055)],
    "ASW": [(("FloREN-softmax",), 0.06, 1.03), (("FloREN-ssl",), 0.06, 0.95), (("Pseudobulk-XGB",), 0.06, 0.87),
            (("GloScope",), 0.06, 0.66), (("SampleCLR-sup",), 0.06, 0.55), (("SampleCLR-unsup",), 0.06, 0.385),
            (("CloudPred",), 0.06, 0.305), (("Pseudobulk",), 0.06, 0.2), (("PULSAR-pbmc",), 0.15, 0.13),
            (("scFeatures", "MrVI-z"), 0.28, 0.065), (("PULSAR-aligned",), 0.28, 0.0), (("MrVI-u",), 0.28, -0.065)],
}
