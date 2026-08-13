"""
x402 Payment validation for gated MCP tools.

Uses invinoveritas API to validate X-PAYMENT headers (carrying invinoveritas api_key)
and enforce pay-per-call semantics for expensive operations.

X-PAYMENT flow:
1. Client sends: X-PAYMENT: <invinoveritas_api_key>
2. Server calls: POST /verify with {api_key, tool, price_sats, token_estimate}
3. invinoveritas responds: 200 (proceed) or 402 with {message, required_sats, topup_url}
"""

import json
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_client: httpx.AsyncClient | None = None


def _get_http_client() -> httpx.AsyncClient:
	"""Return the shared payment client, recreating it after shutdown if needed."""
	global _client
	if _client is None or _client.is_closed:
		_client = httpx.AsyncClient(timeout=10)
	return _client


async def close_payment_client() -> None:
	"""Close the shared payment client's connection pool during server shutdown."""
	global _client
	if _client is not None and not _client.is_closed:
		await _client.aclose()
	_client = None


# Invinoveritas API configuration
# INVINO_API = endpoint URL (e.g., https://api.babyblueviper.com)
# INVINO_API_KEY = optional server-side API key for MCP server authentication to invinoveritas
INVINO_API = os.getenv('INVINO_API')
INVINO_API_KEY = os.getenv('INVINO_API_KEY')  # Optional server-side auth for /verify endpoint

# x402 configuration
X402_VERSION = 1
BASE_USDC_NETWORK = 'base'
USDC_ADDRESS = os.getenv('USDC_ADDRESS')  # USDC on Base

# Amounts advertised in the x402 response, in atomic USDC units
# (1 USDC = 1,000,000 units). These values must never be sent to an API that
# expects satoshis: atomic USDC and sats are unrelated units.
GATED_TOOL_COSTS = {
	'retry_with_browser_use_agent': 1_000_000,  # 1 USDC per agent run
	'browser_extract_content': 100_000,  # 0.1 USDC per extraction
}

# invinoveritas /verify debits a prepaid balance denominated in sats. Keep its
# prices separate and configurable so an atomic-USDC amount is never charged as
# satoshis by mistake.
INVINO_TOOL_PRICES_SATS = {
	'retry_with_browser_use_agent': int(os.getenv('INVINO_AGENT_PRICE_SATS', '1000')),
	'browser_extract_content': int(os.getenv('INVINO_EXTRACT_PRICE_SATS', '100')),
}

# /verify accepts a fixed tool vocabulary. Map Browser Use MCP tool names to the
# closest supported invinoveritas billing category.
INVINO_TOOL_NAMES = {
	'retry_with_browser_use_agent': 'browse',
	'browser_extract_content': 'browse',
}


def is_tool_gated(tool_name: str) -> bool:
	"""Check if a tool requires x402 payment."""
	return tool_name in GATED_TOOL_COSTS


def get_x402_response(
	tool_name: str,
	error_message: str = 'X-PAYMENT header required',
	receiving_wallet: str | None = None,
) -> dict[str, Any]:
	"""
	Generate x402 JSON response for payment-required (402) status.

	"""
	if receiving_wallet is None:
		receiving_wallet = os.getenv('X402_RECEIVING_WALLET')

	max_amount = GATED_TOOL_COSTS.get(tool_name, 1_000_000)

	return {
		'x402Version': X402_VERSION,
		'accepts': [
			{
				'scheme': 'exact',
				'network': BASE_USDC_NETWORK,
				'maxAmountRequired': str(max_amount),  # Atomic USDC (1 USDC = 1e6)
				'resource': tool_name,
				'payTo': receiving_wallet,
				'asset': USDC_ADDRESS,
			}
		],
		'error': error_message,
	}


async def validate_x402_payment(
	tool_name: str,
	x_payment_header: str | None,
) -> tuple[bool, str | None]:
	"""
	Validate X-PAYMENT header (invinoveritas api_key) via invinoveritas /verify.

	X-PAYMENT carries the caller's invinoveritas api_key.
	We call /verify to check their balance and atomically debit if valid.

	Args:
		tool_name: Name of the tool being called
		x_payment_header: Value of X-PAYMENT header (invinoveritas api_key)

	Returns:
		(is_valid, error_message)
		- is_valid=True: Payment is valid, proceed with tool execution
		- is_valid=False: Payment invalid/missing, return 402 response
	"""
	# If tool is not gated, always allow
	if not is_tool_gated(tool_name):
		return True, None

	# If no X-PAYMENT header, deny
	if not x_payment_header:
		return False, 'X-PAYMENT header required (must contain invinoveritas api_key)'

	# If invinoveritas API endpoint not configured, deny gated tools
	if not INVINO_API:
		logger.warning('X402 gating enabled but INVINO_API not set - denying payment-gated tools')
		return False, 'Payment gateway endpoint not configured'

	# Validate via invinoveritas /verify endpoint
	return await _verify_with_invinoveritas(tool_name, x_payment_header)


async def _verify_with_invinoveritas(
	tool_name: str,
	invino_api_key: str,
) -> tuple[bool, str | None]:
	"""
	Call invinoveritas /verify endpoint to validate balance and debit payment.

	Request:
		POST /verify
		{
			"api_key": <caller's invinoveritas api_key>,
			"tool": <tool_name>,
			"price_sats": <cost in satoshis>,
			"token_estimate": <optional usage estimate>
		}

	Response:
		200 OK: Payment deducted, proceed with tool execution
		402 Payment Required: {message, required_sats, topup_url}

	Args:
		tool_name: Name of the tool being called
		invino_api_key: Caller's invinoveritas API key (from X-PAYMENT header)

	Returns:
		(is_valid, error_message)
	"""
	invino_api = INVINO_API
	if not invino_api:
		return False, 'Payment gateway endpoint not configured'

	try:
		price_sats = INVINO_TOOL_PRICES_SATS[tool_name]
		invino_tool_name = INVINO_TOOL_NAMES[tool_name]

		# Build request headers (optional server-side auth)
		headers = {'Content-Type': 'application/json'}
		if INVINO_API_KEY:
			headers['Authorization'] = f'Bearer {INVINO_API_KEY}'

		# Call invinoveritas /verify endpoint
		# Request body contains the CALLER's invinoveritas api_key (from X-PAYMENT)
		client = _get_http_client()
		response = await client.post(
			f'{invino_api}/verify',
			headers=headers,
			json={
				'api_key': invino_api_key,  # Caller's invinoveritas api_key (from X-PAYMENT)
				'tool': invino_tool_name,
				'price_sats': price_sats,
				'token_estimate': 0,
			},
		)

		if response.status_code == 200:
			# Payment deducted, proceed with tool execution
			logger.debug(f'✓ Valid x402 payment for {tool_name} (cost: {price_sats} sats)')
			return True, None

		elif response.status_code == 402:
			# Insufficient balance or invalid api_key
			try:
				data = response.json()
				detail = data.get('detail', data)
				if not isinstance(detail, dict):
					detail = data
				message = detail.get('message', 'Insufficient balance')
				required_sats = detail.get('required_sats', price_sats)
				topup_url = detail.get('topup_url', '')
				if isinstance(topup_url, str) and topup_url.startswith('/'):					
					topup_url = f'{invino_api.rstrip("/")}{topup_url}'
				error_msg = f'{message} (required: {required_sats} sats)'
				if topup_url:
					error_msg += f' - top up at {topup_url}'

				logger.debug(f'✗ Insufficient balance for {tool_name}: {error_msg}')
				return False, error_msg
			except (json.JSONDecodeError, KeyError):
				return False, 'Insufficient balance - top up your invinoveritas account'

		else:
			# Unexpected HTTP status
			logger.error(f'invinoveritas /verify error ({response.status_code}): {response.text}')
			try:
				data = response.json()
				detail = data.get('detail') or data.get('message')
			except (json.JSONDecodeError, ValueError, AttributeError):
				detail = None
			error = f'Payment verification failed ({response.status_code})'
			if detail:
				error += f': {detail}'
			return False, error

	except httpx.TimeoutException:
		logger.error('invinoveritas /verify request timed out')
		return False, 'Payment verification timed out'
	except httpx.RequestError as e:
		logger.error(f'invinoveritas request failed: {e}')
		return False, 'Payment verification unavailable'
	except Exception as e:
		logger.error(f'Unexpected error during payment validation: {e}')
		return False, 'Payment verification error'
