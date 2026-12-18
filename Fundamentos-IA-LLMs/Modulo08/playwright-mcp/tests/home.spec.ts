import { test, expect } from '@playwright/test';

test.beforeEach(async ({ page }) => {
  await page.goto('/vanilla-js-web-app-example/');
});

test('shows an empty form without errors', async ({ page }) => {
  const title = page.getByRole('textbox', { name: 'Image Title' });
  const url = page.getByRole('textbox', { name: 'Image URL' });

  await expect(page).toHaveTitle('TDD Frontend Example');
  await expect(title).toBeEmpty();
  await expect(title).toHaveAttribute('placeholder', 'Image Title');
  await expect(url).toBeEmpty();
  await expect(url).toHaveAttribute('placeholder', 'https://img.com/erick.png');
  await expect(page.getByRole('button', { name: 'Submit Form' })).toBeEnabled();
  await expect(page.getByText('Please type a title for the image.')).toBeHidden();
  await expect(page.getByText('Please type a valid URL')).toBeHidden();
});

test('shows the initial cards with their images', async ({ page }) => {
  await expect(page.getByRole('article').getByRole('heading', { level: 4 })).toHaveText([
    'AI Alien',
    'Predator Night Vision',
    'ET Bilu',
  ]);

  for (const name of ['Image of an AI Alien', 'Image of Predator Night Vision', 'Image of ET Bilu']) {
    const image = page.getByRole('img', { name });
    await expect(image).toBeVisible();
    // naturalWidth is 0 when the image file fails to load
    await expect(image).not.toHaveJSProperty('naturalWidth', 0);
  }
});
