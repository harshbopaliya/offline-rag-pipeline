# Fleet API Reference

## Authentication
The Fleet API uses API keys sent in the X-Lumora-Key header. Keys are created in the Console under Settings → API Keys and expire after 180 days.

## Rate limits
The standard plan allows 600 requests per minute per API key. The enterprise plan allows 3,000 requests per minute. Exceeding the limit returns HTTP 429 with a Retry-After header.

## Endpoints
GET /v2/drones lists all drones in an organisation. POST /v2/missions creates a new inspection mission; a mission must include a site_id and a flight_plan. GET /v2/missions/{id}/report returns the inspection report as JSON once the mission is complete.

## Webhooks
Webhook events are signed with HMAC-SHA256 using the endpoint secret, and the signature is sent in the X-Lumora-Signature header. Webhook deliveries are retried up to 8 times with exponential backoff.
