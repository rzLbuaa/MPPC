# Data handling and access boundaries

This repository distributes source code, documentation and mathematical tests. Keep all clinical material and derived artefacts outside the checkout. The ignore rules are a convenience and cannot inspect the contents of source files.

- Use generated symbols for local tests and public issue reports. Do not post clinical text, screenshots, site identities, patient-level or aggregate results, weights, logs, secret material or private error traces.
- The optional Word reader is intended for trusted local documents only. It reads data into memory. An explicit summary printed to a shell may be captured by terminal history tools, notebook outputs or CI logs.
- Keep local adapters, mappings, credentials and endpoint configuration in approved private systems. Implement authentication and policy decisions in the host application. Recheck permissions for each use, including in-flight requests and cached references.
- Code running inside the same Python process can read local state. The numerical federation example does not establish cryptographic confidentiality. Review state transitions and typed references do not enforce isolation between users.
- If a private disclosure channel is available, use it for sensitive software reports. A public report should contain only a minimal reproduction using invented tokens.

[Restricted execution](docs/compute.md) describes the external authorisation requirement and the limits of the interface.
