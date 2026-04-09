/** @type {import('jest').Config} */
module.exports = {
  testEnvironment: 'node',
  testMatch: ['**/test_integration_cli.ts', '**/test_cli.ts', '**/test_push_notifier.ts', '**/test_report_generator.ts'],
  moduleFileExtensions: ['ts', 'tsx', 'js', 'jsx', 'json', 'node'],
  transform: {
    '^.+\\.tsx?$': ['ts-jest', {
      tsconfig: 'tsconfig.json'
    }]
  },
  forceExit: true,
  detectOpenHandles: false
};