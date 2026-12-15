# Engineering Practices

## Code review
Every pull request needs at least one approving review. Changes to flight-control code require two approvals, one of which must come from the Flight Safety team.

## Deployments
Backend services are deployed with a canary strategy: 5% of traffic for 30 minutes, then 50%, then 100%. Deploys are frozen from Friday 16:00 IST until Monday 10:00 IST.

## Testing
The minimum unit test coverage for backend services is 80%. Flight-control firmware must pass the hardware-in-the-loop suite before release.

## ML models
Production ML models are versioned in the model registry and must ship with a model card. A model may be promoted to production only if it beats the current model on the frozen evaluation set.
