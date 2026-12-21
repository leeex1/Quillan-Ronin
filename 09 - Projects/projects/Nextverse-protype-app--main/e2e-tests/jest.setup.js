// Test setup file (Vitest)
require('dotenv').config();
if (typeof vi !== 'undefined' && typeof vi.setConfig === 'function') {
  vi.setConfig({ testTimeout: parseInt(process.env.TIMEOUT || '30000', 10) });
}
