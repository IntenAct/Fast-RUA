import {test, expect} from '@playwright/test';
test('automatic startup, services, saved settings and real three.js scene from recorded feedback', async ({
  page,
  context,
}, testInfo) => {
  test.setTimeout(50000);
  const errors: string[] = [];
  page.on('response', (res) => {
    if (res.status() >= 400) errors.push(res.status() + ' ' + res.url());
  });
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (e) => {
    if (e.type() === 'error') console.log(e.text());
  });
  await page.goto('/');
  const button = (name: string) => page.getByRole('button', {name, exact: true});
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible({timeout: 15000});
  await expect(page.locator('input[type=password]')).toHaveCount(0);
  await expect(button('使能双臂')).toBeDisabled();
  await page.screenshot({path: testInfo.outputPath('station.png'), fullPage: true});
  const other = await context.newPage();
  await other.goto('/');
  await expect(other.getByText(/确认没有其他控制页面/)).toBeVisible();
  await other.close();
  await expect(button('停止模型推理')).toBeDisabled();
  await expect(button('停止推理服务')).toBeDisabled();
  await button('启动推理服务').click();
  await expect(page.getByText('Gateway · 运行中')).toBeVisible({timeout: 12000});
  await page.getByLabel('任务指令').fill('等待模型回复');
  await button('执行任务').click();
  await button('确认运行任务').click();
  const inference = async () => (await page.request.get('/test/inference')).json();
  await expect.poll(inference, {timeout: 10000}).toMatchObject({requests: 1});
  await expect(button('停止推理服务')).toBeDisabled();
  await button('停止模型推理').click();
  await expect.poll(inference).toMatchObject({disconnected: true});
  await expect(page.getByText('任务已人工停止')).toBeVisible();
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible();
  await expect(button('停止模型推理')).toBeDisabled();
  const next = await page.request.post('http://127.0.0.1:28844/v1/chat/completions', {data: {messages: []}});
  expect(next.status()).toBe(200);
  await button('停止推理服务').click();
  await expect(page.getByText('Gateway · 未启动')).toBeVisible();
  await expect(page.getByText('vLLM · 外部服务')).toBeVisible();
  await expect(button('停止推理服务')).toBeDisabled();
  await button('停止运动').click();
  await expect(page.getByText(/停止请求已发送/)).toBeVisible();
  await button('释放控制').first().click();
  await button('确认释放控制').click();
  await expect(button('连接设备')).toBeEnabled();
  await page.reload();
  await expect(button('连接设备')).toBeEnabled();
  await button('连接设备').click();
  await expect(page.getByText('只读预览')).toBeVisible();
  await expect
    .poll(() =>
      page
        .locator('.camera img')
        .evaluateAll((images) => images.filter((i) => (i as HTMLImageElement).naturalWidth > 0).length),
    )
    .toBe(3);
  await button('使能双臂').click();
  await button('确认使能双臂').click();
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible();
  await button('回零预检').click();
  await expect(page.getByText(/回零会先打开双爪/)).toBeVisible();
  const home = page.getByRole('button', {name: /确认机械回零 ·/});
  const response = page.waitForResponse('**/api/home', {timeout: 5000});
  await home.click();
  await expect(page.locator('.dialog')).toHaveCount(0);
  expect((await response).ok()).toBe(true);
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible();
  await expect(home).toHaveCount(0);
  await button('释放控制').first().click();
  await button('确认释放控制').click();
  await expect(button('连接设备')).toBeVisible();
  await button('服务管理').click();
  await expect(page.getByText('vLLM', {exact: true})).toBeVisible();
  await button('系统设置').click();
  await page.getByLabel('最大步数').fill('123');
  await button('保存配置').click();
  await expect(page.getByText('配置已保存')).toBeVisible();
  await page.reload();
  await button('系统设置').click();
  await expect(page.getByLabel('最大步数')).toHaveValue('123');
  await button('历史记录').click();
  await page.getByText('轨迹检查').click();
  await expect(page.locator('canvas')).toBeVisible();
  await expect(page.locator('[data-side=left]')).toHaveAttribute('style', /left:/, {timeout: 10000});
  await button('播放').click();
  await expect(page.getByText('1.1 s', {exact: false})).toBeVisible();
  await page.screenshot({path: testInfo.outputPath('scene.png')});
  await page.setViewportSize({width: 390, height: 844});
  await button('工作台').click();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect(errors).toEqual([]);
});
