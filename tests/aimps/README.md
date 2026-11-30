# Embedding AIMPs for the tests

`EMB-AIMP`: MgO's Mg²⁺ (`Mg.EMB-AIMP.author.0s.0s.ECP.Mg0`) and O²⁻ (`O.EMB-AIMP.author.0s.0s.ECP.O1`) sites as
this program's self-consistent embedded ion (SCEI) stage wrote them. Ädelsten bundles no embedding AIMPs;
`.cargo/config.toml` names this directory in `AEDELSTEN_BASIS_LIBRARY` for every `cargo test` and `cargo run`.
