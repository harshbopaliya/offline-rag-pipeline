# Fleet Platform On-Call Runbook

## Rotation
The fleet platform on-call rotation is one week long and hands over every Monday at 10:00 IST. The primary on-call engineer must acknowledge a page within 5 minutes; if not, the page escalates to the secondary on-call after 10 minutes.

## Severity levels
SEV1 means more than 25% of active drones have lost telemetry, or any drone has lost control link in flight. SEV2 means a single customer site is degraded. SEV3 covers non-urgent bugs.

## Telemetry outage procedure
If the telemetry ingest lag exceeds 90 seconds, first check the Kafka consumer group named fleet-telemetry-v3. Restart the ingest workers with the command `fleetctl restart ingest --region <region>`. If lag does not recover within 15 minutes, declare a SEV1.

## Postmortems
Every SEV1 requires a blameless postmortem published within 5 business days.
