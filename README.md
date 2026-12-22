# DeepSeek Client

A reverse-engineered client for interacting with DeepSeek's API services.

## Project Structure

- **server/**: Flask-based API server that provides OpenAI-compatible endpoints
  - `api.py`: Main server routes and handlers
  - `config.py`: Server configuration
  - `openai_format.py`: OpenAI API format conversion
  - `ratelimit.py`: Rate limiting middleware
  - `session_map.py`: Session management
  - `schemas.py`: Pydantic schemas for request/response validation

- **Client-side utilities**:
  - `api_client.py`: HTTP client for interacting with DeepSeek API
  - `refresh_token.py`: Token refresh functionality
  - `repl.py`: Interactive REPL for testing API calls
  - `waf_solver.py`: Cloudflare WAF bypass mechanism
  - `run.py`: Entry point for running the server

## Purpose

This appears to be a tool for programmatic access to DeepSeek's models, potentially:
1. Bypassing Cloudflare protection (WAF solver)
2. Managing authentication tokens
3. Providing an OpenAI-compatible API interface
4. Enabling REPL-based interaction for testing/development

## Usage

```bash
# Start the server
python run.py

# Use the REPL for interactive testing
python repl.py

# Refresh authentication token
python refresh_token.py
```

## Notes

This project is likely intended for developers who want to integrate DeepSeek's models
into their applications using an OpenAI-compatible API format, while handling
the authentication and protection layers automatically.
