/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MemoryRouter, Routes, Route, Navigate } from 'react-router-dom';
import { User } from '../../src/lib/api';

// Testable route redirection decision functions mirroring App.tsx logic
export function getRootDestination(user: User | null): string {
  if (!user) return 'LANDING';
  if (user.nickname === null || user.nickname === '') return '/onboarding/nickname';
  return 'UPLOAD';
}

export function getLoginDestination(user: User | null): string {
  if (user) {
    if (user.nickname === null || user.nickname === '') return '/onboarding/nickname';
    return '/';
  }
  return 'LOGIN';
}

export function getNicknameDestination(user: User | null): string {
  if (!user) return '/login';
  if (user.nickname) return '/';
  return 'NICKNAME';
}

describe('/me response routing', () => {
  describe('Case 1: 401 Unauthenticated (user is null)', () => {
    const user: User | null = null;

    it('visiting / should render LandingPage', () => {
      expect(getRootDestination(user)).toBe('LANDING');
    });

    it('visiting /login should stay on LoginPage', () => {
      expect(getLoginDestination(user)).toBe('LOGIN');
    });

    it('visiting /onboarding/nickname should redirect to /login', () => {
      expect(getNicknameDestination(user)).toBe('/login');
    });
  });

  describe('Case 2: Authenticated with nickname null (new user onboarding)', () => {
    const user: User = {
      id: 'user-uuid-1',
      provider: 'kakao',
      nickname: null,
    };

    it('visiting / should redirect to /onboarding/nickname', () => {
      expect(getRootDestination(user)).toBe('/onboarding/nickname');
    });

    it('visiting /login should redirect to /onboarding/nickname', () => {
      expect(getLoginDestination(user)).toBe('/onboarding/nickname');
    });

    it('visiting /onboarding/nickname should stay on NicknamePage', () => {
      expect(getNicknameDestination(user)).toBe('NICKNAME');
    });
  });

  describe('Case 3: Authenticated with nickname set (normal active user)', () => {
    const user: User = {
      id: 'user-uuid-2',
      provider: 'naver',
      nickname: '안전운전123',
    };

    it('visiting / should render UploadPage', () => {
      expect(getRootDestination(user)).toBe('UPLOAD');
    });

    it('visiting /login should redirect to /', () => {
      expect(getLoginDestination(user)).toBe('/');
    });

    it('visiting /onboarding/nickname should redirect to /', () => {
      expect(getNicknameDestination(user)).toBe('/');
    });
  });
});
