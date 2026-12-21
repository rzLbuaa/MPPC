# Data handling and public releases

## What the example can establish

The executable paths use trusted, in-process Python objects. The synthetic example and tests cover field projection, stale-reference rejection, explicit abstention and staged review. It can test those local rules only. The public package has no hospital identity provider, remote index, private client, secure transport, cryptographic execution or trained clinical model.

- Keep all real records, images, prompts, source text, evidence identifiers, permissions, model updates, private adapters and execution traces outside the public checkout.
- Do not place deployment URLs, authentication material, operational diagrams or private SDKs in examples, issues, notebooks or build logs. Use the responsible institution's private reporting channel for sensitive incidents.
- Treat intermediate arrays and all identifiers as confidential. Omitting selected fields from object representations reduces accidental logging. It does not protect memory, exceptions or serialisation.
- Run the manuscript verifier only on a local, trusted file. Keep the document and any derived JSON out of public workflows. Small denominators and per-site results can be sensitive.
- Use local arithmetic solely with synthetic inputs. The restricted call requires an independently authorised implementation. Revocation prevents subsequent use through the example API. It cannot erase information already seen.

## Export only reviewed files

This repository contains a positive list of source paths and byte digests in [PUBLIC.sha256](PUBLIC.sha256).
The [exporter](tools/export_public.py) rejects changed bytes, unexpected path types, symbolic links and missing listed files. Unlisted files are never copied. It does not authenticate the person who approved a change.

```sh
python tools/export_public.py --check
python tools/export_public.py --output MPPC-public.zip
```

The exporter creates a new ZIP and refuses to overwrite existing files. Its root is `MPPC-main/`. It includes the checked sources, tests, English documentation, licence and the manifest itself. For an approved edit, review the actual diff and update only the corresponding SHA-256 entries with hashes of the reviewed bytes. Keep the manifest, exporter and CI definition under review. Use LF line endings.

For a public release, work from the extracted, reviewed archive in a clean directory. Build a wheel there. An ordinary build in a mixed private tree could package extra Python modules. Ignore patterns, manifests and CI checks do not prevent a direct Git push of private material. Review staged paths, history, tags, releases and action logs separately before publication. A subsequent deletion cannot recall material already shared.
