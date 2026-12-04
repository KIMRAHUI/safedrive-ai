import { describe, it, expect } from 'vitest';
import { validateNicknameFormat } from '../../src/pages/NicknamePage';

describe('nickname validation', () => {
  it('should accept valid Korean nicknames (2~16 chars)', () => {
    expect(validateNicknameFormat('홍길동')).toBe(true);
    expect(validateNicknameFormat('안전운전123')).toBe(true);
    expect(validateNicknameFormat('가나')).toBe(true);
  });

  it('should accept valid English and alphanumeric nicknames', () => {
    expect(validateNicknameFormat('driver')).toBe(true);
    expect(validateNicknameFormat('safe_driver_99')).toBe(true);
    expect(validateNicknameFormat('user_1234567890_')).toBe(true); // 16 chars
  });

  it('should reject length < 2 chars', () => {
    expect(validateNicknameFormat('')).toBe(false);
    expect(validateNicknameFormat('가')).toBe(false);
    expect(validateNicknameFormat('a')).toBe(false);
  });

  it('should reject length > 16 chars', () => {
    expect(validateNicknameFormat('가나다라마바사아자차카타파하하나둘')).toBe(false); // 17 chars
    expect(validateNicknameFormat('abcdefghijklmnopq')).toBe(false); // 17 chars
  });

  it('should reject special characters other than underscore', () => {
    expect(validateNicknameFormat('안전!운전')).toBe(false);
    expect(validateNicknameFormat('driver@home')).toBe(false);
    expect(validateNicknameFormat('user#1')).toBe(false);
    expect(validateNicknameFormat('safe-drive')).toBe(false); // hyphen rejected
  });

  it('should reject whitespace', () => {
    expect(validateNicknameFormat('안전 운전')).toBe(false);
    expect(validateNicknameFormat(' driver')).toBe(false);
    expect(validateNicknameFormat('driver ')).toBe(false);
  });
});
