# Security and dependency notice

This is an educational portfolio demonstration intended for local execution with synthetic data. It does not accept untrusted image uploads or invoke Pillow `ImageMath`.

## Known dependency advisory

Pillow 13.0.0 is present transitively through the Streamlit UI stack and is affected by [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) / CVE-2026-137940. The advisory describes a local availability failure in `ImageMath` integer division/modulo. No compatible patched release was available when this project was published. The affected functionality is not used by this application.

The project owner accepted this specific documented residual risk for publication. The advisory is not suppressed or dismissed. Keep GitHub dependency alerts and security updates enabled; recheck for a patched Pillow release before upgrades. Do not add untrusted image processing or `ImageMath` calls without a new security review.

If a vulnerability is found in this project, report it privately through GitHub's security advisory feature.
