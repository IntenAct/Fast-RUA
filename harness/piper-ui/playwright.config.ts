import {defineConfig} from '@playwright/test';
export default defineConfig({
  testMatch: 'browser.spec.ts',
  timeout: 30000,
  use: {
    ignoreHTTPSErrors: true,
    baseURL: 'https://127.0.0.1:28842',
    launchOptions: {channel: 'chrome', args: ['--enable-unsafe-swiftshader']},
    viewport: {width: 1440, height: 1000},
  },
  webServer: {
    command:
      'cd ../.. && PYTHONPATH=harness/src OPENBLAS_NUM_THREADS=1 .venv-piper/bin/python tests/piper_web_fixture.py',
    url: 'https://127.0.0.1:28842',
    ignoreHTTPSErrors: true,
    gracefulShutdown: {signal: 'SIGTERM', timeout: 5000},
  },
});
