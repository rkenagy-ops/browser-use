"""
x402 payment gate for expensive Browser-Use MCP tools (Architecture A).

Billing is CDP-facilitator-settled x402 to Browser-Use's own payTo/resource.
invinoveritas is not in the payment path.

Flow:
1. Client calls a gated tool without payment → 402 with x402 v2 accepts[]
2. Client signs a USDC-on-Base payment for our resource URI and retries with X-PAYMENT
3. Server verifies + settles that payload via the CDP facilitator
4. On successful settlement, the gated tool runs

Free (ungated) tools bypass this module entirely.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import random
import time
from typing import Any
from urllib.parse import urlparse

import httpx
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

logger = logging.getLogger(__name__)

_client: httpx.AsyncClient | None = None

# CDP facilitator (Coinbase Developer Platform)
CDP_FACILITATOR_URL = os.getenv('CDP_FACILITATOR_URL', 'https://api.cdp.coinbase.com/platform/v2/x402').rstrip('/')
CDP_API_KEY_ID = os.getenv('CDP_API_KEY_ID')
CDP_API_KEY_SECRET = os.getenv('CDP_API_KEY_SECRET')

# Seller configuration — payTo is Browser-Use's receiving wallet
X402_RECEIVING_WALLET = os.getenv('X402_RECEIVING_WALLET')
X402_RESOURCE_BASE_URL = os.getenv('X402_RESOURCE_BASE_URL', 'https://browser-use.com/mcp/tools').rstrip('/')

# x402 v2 / Base mainnet USDC
X402_VERSION = 2
BASE_USDC_NETWORK = 'eip155:8453'
USDC_ADDRESS = os.getenv('USDC_ADDRESS', '0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913')
USDC_EXTRA = {'name': 'USDC', 'version': '2'}
MAX_TIMEOUT_SECONDS = int(os.getenv('X402_MAX_TIMEOUT_SECONDS', '60'))

# Amounts in atomic USDC (1 USDC = 1e6)
GATED_TOOL_COSTS = {
	'retry_with_browser_use_agent': int(os.getenv('X402_AGENT_AMOUNT', '1000000')),  # 1 USDC
	'browser_extract_content': int(os.getenv('X402_EXTRACT_AMOUNT', '100000')),  # 0.1 USDC
}

GATED_TOOL_DESCRIPTIONS = {
	'retry_with_browser_use_agent': 'Browser-Use autonomous agent run (LLM + browser)',
	'browser_extract_content': 'Browser-Use LLM content extraction',
}


def _get_http_client() -> httpx.AsyncClient:
	"""Return the shared payment client, recreating it after shutdown if needed."""
	global _client
	if _client is None or _client.is_closed:
		_client = httpx.AsyncClient(timeout=30)
	return _client


async def close_payment_client() -> None:
	"""Close the shared payment client's connection pool during server shutdown."""
	global _client
	if _client is not None and not _client.is_closed:
		await _client.aclose()
	_client = None


def is_tool_gated(tool_name: str) -> bool:
	"""Return True when the MCP tool requires an x402 payment."""
	return tool_name in GATED_TOOL_COSTS


def get_resource_url(tool_name: str) -> str:
	"""Stable resource URI naming the Browser-Use work being paid for."""
	return f'{X402_RESOURCE_BASE_URL}/{tool_name}'


def get_payment_requirements(
	tool_name: str,
	receiving_wallet: str | None = None,
) -> dict[str, Any]:
	"""Build the x402 v2 paymentRequirements object for a gated tool."""
	pay_to = receiving_wallet if receiving_wallet is not None else X402_RECEIVING_WALLET
	amount = GATED_TOOL_COSTS.get(tool_name, 1_000_000)
	return {
		'scheme': 'exact',
		'network': BASE_USDC_NETWORK,
		'asset': USDC_ADDRESS,
		'amount': str(amount),
		'payTo': pay_to,
		'maxTimeoutSeconds': MAX_TIMEOUT_SECONDS,
		'extra': dict(USDC_EXTRA),
	}


def get_x402_response(
	tool_name: str,
	error_message: str = 'X-PAYMENT header required',
	receiving_wallet: str | None = None,
) -> dict[str, Any]:
	"""
	Generate the x402 Payment Required JSON body (no WWW-Authenticate header).

	accepts[].resource names the Browser-Use work being paid for. Facilitator
	verify/settle uses get_payment_requirements() without that field.
	"""
	requirements = get_payment_requirements(tool_name, receiving_wallet=receiving_wallet)
	resource_url = get_resource_url(tool_name)
	accept = {
		**requirements,
		'resource': resource_url,
		'description': GATED_TOOL_DESCRIPTIONS.get(tool_name, tool_name),
	}
	return {
		'x402Version': X402_VERSION,
		'resource': resource_url,
		'accepts': [accept],
		'error': error_message,
	}


def _parse_payment_payload(x_payment_header: str) -> dict[str, Any]:
	"""Parse X-PAYMENT as JSON or base64-encoded JSON payment payload."""
	raw = x_payment_header.strip()
	candidates = [raw]
	try:
		candidates.append(base64.b64decode(raw, validate=False).decode('utf-8'))
	except (ValueError, UnicodeDecodeError):
		pass

	for candidate in candidates:
		try:
			payload = json.loads(candidate)
		except json.JSONDecodeError:
			continue
		if isinstance(payload, dict):
			return payload

	raise ValueError('X-PAYMENT must be a JSON or base64-encoded x402 payment payload')


def _parse_private_key(key_data: str) -> ec.EllipticCurvePrivateKey | ed25519.Ed25519PrivateKey:
	"""Parse a CDP API key secret (PEM EC or base64 Ed25519)."""
	if '\\n' in key_data:
		key_data = key_data.replace('\\n', '\n')

	try:
		key = serialization.load_pem_private_key(key_data.encode(), password=None)
		if isinstance(key, ec.EllipticCurvePrivateKey):
			return key
	except Exception:
		pass

	try:
		decoded = base64.b64decode(key_data)
		if len(decoded) == 64:
			return ed25519.Ed25519PrivateKey.from_private_bytes(decoded[:32])
	except Exception:
		pass

	raise ValueError('CDP_API_KEY_SECRET must be a PEM EC key or base64 Ed25519 key')


def _generate_cdp_jwt(request_method: str, request_host: str, request_path: str) -> str:
	"""Generate a short-lived CDP Bearer JWT for facilitator verify/settle."""
	if not CDP_API_KEY_ID or not CDP_API_KEY_SECRET:
		raise ValueError('CDP_API_KEY_ID and CDP_API_KEY_SECRET are required')

	private_key = _parse_private_key(CDP_API_KEY_SECRET)
	if isinstance(private_key, ec.EllipticCurvePrivateKey):
		algorithm = 'ES256'
	elif isinstance(private_key, ed25519.Ed25519PrivateKey):
		algorithm = 'EdDSA'
	else:
		raise ValueError('Unsupported CDP API key type')

	now = int(time.time())
	headers = {
		'alg': algorithm,
		'kid': CDP_API_KEY_ID,
		'typ': 'JWT',
		'nonce': ''.join(random.choices('0123456789', k=16)),
	}
	claims = {
		'sub': CDP_API_KEY_ID,
		'iss': 'cdp',
		'nbf': now,
		'exp': now + 120,
		'uris': [f'{request_method.upper()} {request_host}{request_path}'],
	}
	return jwt.encode(claims, private_key, algorithm=algorithm, headers=headers)


def _facilitator_auth_headers(path: str) -> dict[str, str]:
	"""Build Authorization headers for a CDP facilitator request path."""
	headers = {'Content-Type': 'application/json', 'Accept': 'application/json'}
	if not CDP_API_KEY_ID or not CDP_API_KEY_SECRET:
		return headers

	parsed = urlparse(CDP_FACILITATOR_URL)
	host = parsed.netloc or 'api.cdp.coinbase.com'
	# CDP JWTs bind to the full platform path (e.g. /platform/v2/x402/verify).
	base_path = parsed.path.rstrip('/') or '/platform/v2/x402'
	request_path = f'{base_path}{path}'
	token = _generate_cdp_jwt('POST', host, request_path)
	headers['Authorization'] = f'Bearer {token}'
	return headers


async def validate_x402_payment(
	tool_name: str,
	x_payment_header: str | None,
) -> tuple[bool, str | None]:
	"""
	Verify + settle an x402 payment via the CDP facilitator.

	Returns:
		(True, None) when payment cleared and the tool may run
		(False, error) when payment is missing/invalid — caller should return 402
	"""
	if not is_tool_gated(tool_name):
		return True, None

	if not x_payment_header:
		return False, 'X-PAYMENT header required (x402 payment payload)'

	if not X402_RECEIVING_WALLET:
		logger.warning('X402 gating enabled but X402_RECEIVING_WALLET is not set')
		return False, 'Payment receiving wallet not configured'

	# CDP hosted facilitator requires API credentials; other facilitators may not.
	if 'api.cdp.coinbase.com' in CDP_FACILITATOR_URL and (not CDP_API_KEY_ID or not CDP_API_KEY_SECRET):
		logger.warning('X402 gating enabled but CDP API credentials are not set')
		return False, 'CDP facilitator credentials not configured'

	try:
		payment_payload = _parse_payment_payload(x_payment_header)
	except ValueError as e:
		return False, str(e)

	requirements = get_payment_requirements(tool_name)
	if not requirements.get('payTo'):
		return False, 'Payment receiving wallet not configured'

	return await _verify_and_settle_with_facilitator(tool_name, payment_payload, requirements)


async def _verify_and_settle_with_facilitator(
	tool_name: str,
	payment_payload: dict[str, Any],
	payment_requirements: dict[str, Any],
) -> tuple[bool, str | None]:
	"""POST /verify then /settle against the configured CDP facilitator."""
	body = {
		'x402Version': payment_payload.get('x402Version', X402_VERSION),
		'paymentPayload': payment_payload,
		'paymentRequirements': payment_requirements,
	}
	client = _get_http_client()

	try:
		verify_response = await client.post(
			f'{CDP_FACILITATOR_URL}/verify',
			headers=_facilitator_auth_headers('/verify'),
			json=body,
		)
	except httpx.TimeoutException:
		logger.error('CDP facilitator /verify timed out')
		return False, 'Payment verification timed out'
	except httpx.RequestError as e:
		logger.error(f'CDP facilitator /verify request failed: {e}')
		return False, 'Payment verification unavailable'

	if verify_response.status_code != 200:
		return False, _facilitator_error_message('verify', verify_response)

	try:
		verify_data = verify_response.json()
	except (json.JSONDecodeError, ValueError):
		return False, 'Payment verification returned invalid JSON'

	if verify_data.get('isValid') is not True:
		reason = verify_data.get('invalidMessage') or verify_data.get('invalidReason') or 'Payment invalid'
		logger.debug(f'✗ Facilitator rejected payment for {tool_name}: {reason}')
		return False, str(reason)

	try:
		settle_response = await client.post(
			f'{CDP_FACILITATOR_URL}/settle',
			headers=_facilitator_auth_headers('/settle'),
			json=body,
		)
	except httpx.TimeoutException:
		logger.error('CDP facilitator /settle timed out')
		return False, 'Payment settlement timed out'
	except httpx.RequestError as e:
		logger.error(f'CDP facilitator /settle request failed: {e}')
		return False, 'Payment settlement unavailable'

	if settle_response.status_code != 200:
		return False, _facilitator_error_message('settle', settle_response)

	try:
		settle_data = settle_response.json()
	except (json.JSONDecodeError, ValueError):
		return False, 'Payment settlement returned invalid JSON'

	# CDP / x402 facilitators return success=true on cleared settlement.
	if settle_data.get('success') is True or settle_data.get('isSuccessful') is True:
		logger.debug(f'✓ Settled x402 payment for {tool_name}')
		return True, None

	reason = settle_data.get('errorReason') or settle_data.get('errorMessage') or settle_data.get('message')
	if reason:
		return False, f'Payment settlement failed: {reason}'
	return False, 'Payment settlement failed'


def _facilitator_error_message(action: str, response: httpx.Response) -> str:
	"""Extract a useful error string from a non-200 facilitator response."""
	logger.error(f'CDP facilitator /{action} error ({response.status_code}): {response.text}')
	try:
		data = response.json()
	except (json.JSONDecodeError, ValueError):
		return f'Payment {action} failed ({response.status_code})'

	detail = (
		data.get('invalidMessage')
		or data.get('errorMessage')
		or data.get('message')
		or data.get('errorReason')
		or data.get('detail')
	)
	if detail:
		return f'Payment {action} failed ({response.status_code}): {detail}'
	return f'Payment {action} failed ({response.status_code})'
