import React from 'react';
import { LoginPage } from '../LoginPage';

export const WebLoginPreview: React.FC = () => {
  return <LoginPage previewMode={true} />;
};

export default WebLoginPreview;
