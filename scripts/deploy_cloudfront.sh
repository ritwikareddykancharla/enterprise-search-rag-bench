#!/usr/bin/env bash
set -euo pipefail

unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_DEFAULT_PROFILE AWS_CREDENTIAL_EXPIRATION
export AWS_PROFILE="portfolio"
export AWS_REGION="${AWS_REGION:-us-west-2}"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
BUCKET_NAME="erag-search-web-${ACCOUNT_ID}-${AWS_REGION}"
LAMBDA_NAME="erag-search-api-origin"
ROLE_NAME="erag-search-lambda-role"
OAC_NAME="erag-search-oac"
DIST_COMMENT="Enterprise Search RAG Bench"
RATE_LIMIT_LAYER="arn:aws:lambda:us-west-2:796330847946:layer:portfolio-bedrock-rate-limiter:2"
RATE_LIMIT_TABLE="PortfolioBedrockRateLimit"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Deploying Enterprise Search with RAG to AWS ($ACCOUNT_ID / $AWS_REGION) ==="

# 1. IAM Role for Lambda + Bedrock InvokeModel/Converse + DynamoDB Rate-Limiter Table
if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document '{
    "Version":"2012-10-17",
    "Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]
  }' >/dev/null
  aws iam attach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  echo "Waiting 10s for IAM role propagation..."
  sleep 10
fi

aws iam delete-role-policy --role-name "$ROLE_NAME" --policy-name BedrockInvoke >/dev/null 2>&1 || true
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name DenyAllBedrockAndPolly --policy-document '{
  "Version":"2012-10-17",
  "Statement":[{"Sid":"ExplicitDenyAllBedrockAndPollyNoPaywallLeak","Effect":"Deny","Action":["bedrock:*","bedrock-runtime:*","bedrock-agent:*","bedrock-agent-runtime:*","polly:*"],"Resource":"*"}]
}'
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name PortfolioBedrockRateLimitAccess --policy-document "{
  \"Version\":\"2012-10-17\",
  \"Statement\":[{
    \"Sid\":\"PortfolioRateLimitTableWrite\",
    \"Effect\":\"Allow\",
    \"Action\":[\"dynamodb:UpdateItem\",\"dynamodb:GetItem\"],
    \"Resource\":\"arn:aws:dynamodb:${AWS_REGION}:${ACCOUNT_ID}:table/${RATE_LIMIT_TABLE}\"
  }]
}"
ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${ROLE_NAME}"

# 2. Build slim Linux x86_64 Python 3.12 Lambda package (pydantic + enterprise_search + pre-embedded index)
PKG_DIR="/tmp/erag_search_lambda_pkg"
TMP_ZIP="/tmp/erag_search_lambda.zip"
rm -rf "$PKG_DIR" "$TMP_ZIP"
mkdir -p "$PKG_DIR"

echo "Packaging Linux x86_64 Python 3.12 dependencies (pydantic)..."
uv pip install \
  --python-platform x86_64-manylinux2014 \
  --python-version 3.12 \
  --target "$PKG_DIR" \
  pydantic >/dev/null

find "$PKG_DIR" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$PKG_DIR" -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true

mkdir -p "$PKG_DIR/enterprise_search" "$PKG_DIR/bench/data" "$PKG_DIR/bench/results"
cp -R "$REPO_ROOT/src/enterprise_search/"* "$PKG_DIR/enterprise_search/"
rm -f "$PKG_DIR/enterprise_search/api.py"
cp "$REPO_ROOT/bench/data/corpus.jsonl" "$PKG_DIR/bench/data/corpus.jsonl"
cp "$REPO_ROOT/bench/data/questions_60.jsonl" "$PKG_DIR/bench/data/questions_60.jsonl"
cp "$REPO_ROOT/bench/data/prod_index_bundle.json" "$PKG_DIR/bench/data/prod_index_bundle.json"
cp "$REPO_ROOT/bench/data/baseline_index_bundle.json" "$PKG_DIR/bench/data/baseline_index_bundle.json"
cp "$REPO_ROOT/bench/results/results.json" "$PKG_DIR/bench/results/results.json"
find "$PKG_DIR/enterprise_search" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

(cd "$PKG_DIR" && zip -qr "$TMP_ZIP" .)
echo "Packaged Lambda zip: $(du -sh "$TMP_ZIP" | awk '{print $1}')"

ENV_JSON="{
  \"Variables\": {
    \"PYTHONPATH\": \"/var/task:/opt/python\",
    \"PORTFOLIO_RATE_LIMIT_ENABLED\": \"1\",
    \"PORTFOLIO_RATE_LIMIT_TABLE\": \"${RATE_LIMIT_TABLE}\",
    \"PORTFOLIO_RATE_LIMIT_REGION\": \"${AWS_REGION}\"
  }
}"

# Upload Lambda zip via S3 if > 45MB, else direct fileb
ZIP_BYTES="$(stat -f%z "$TMP_ZIP")"
echo "Lambda zip size: ${ZIP_BYTES} bytes"

if ! aws s3api head-bucket --bucket "$BUCKET_NAME" >/dev/null 2>&1; then
  aws s3api create-bucket --bucket "$BUCKET_NAME" --region "$AWS_REGION" \
    --create-bucket-configuration "LocationConstraint=${AWS_REGION}" >/dev/null
  aws s3api put-public-access-block --bucket "$BUCKET_NAME" \
    --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi

if [ "$ZIP_BYTES" -gt 45000000 ]; then
  aws s3 cp "$TMP_ZIP" "s3://${BUCKET_NAME}/_deploy/lambda.zip" >/dev/null
  CODE_ARG="--s3-bucket ${BUCKET_NAME} --s3-key _deploy/lambda.zip"
else
  CODE_ARG="--zip-file fileb://${TMP_ZIP}"
fi

if aws lambda get-function --function-name "$LAMBDA_NAME" >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  aws lambda update-function-code --function-name "$LAMBDA_NAME" $CODE_ARG >/dev/null
  aws lambda wait function-updated --function-name "$LAMBDA_NAME"
  aws lambda update-function-configuration \
    --function-name "$LAMBDA_NAME" \
    --runtime python3.12 \
    --handler enterprise_search.lambda_handler.handler \
    --memory-size 1024 \
    --timeout 30 \
    --layers "$RATE_LIMIT_LAYER" \
    --environment "$ENV_JSON" >/dev/null
  aws lambda wait function-updated --function-name "$LAMBDA_NAME"
else
  if [ "$ZIP_BYTES" -gt 45000000 ]; then
    aws lambda create-function \
      --function-name "$LAMBDA_NAME" \
      --runtime python3.12 \
      --handler enterprise_search.lambda_handler.handler \
      --role "$ROLE_ARN" \
      --memory-size 1024 \
      --timeout 30 \
      --layers "$RATE_LIMIT_LAYER" \
      --environment "$ENV_JSON" \
      --code "S3Bucket=${BUCKET_NAME},S3Key=_deploy/lambda.zip" >/dev/null
  else
    aws lambda create-function \
      --function-name "$LAMBDA_NAME" \
      --runtime python3.12 \
      --handler enterprise_search.lambda_handler.handler \
      --role "$ROLE_ARN" \
      --memory-size 1024 \
      --timeout 30 \
      --layers "$RATE_LIMIT_LAYER" \
      --environment "$ENV_JSON" \
      --zip-file "fileb://${TMP_ZIP}" >/dev/null
  fi
  aws lambda wait function-active-v2 --function-name "$LAMBDA_NAME"
fi

# 3. Lambda Function URL + Dual Public Permissions
FUNC_URL="$(aws lambda get-function-url-config --function-name "$LAMBDA_NAME" --query FunctionUrl --output text 2>/dev/null || true)"
if [ -z "$FUNC_URL" ] || [ "$FUNC_URL" = "None" ]; then
  FUNC_URL="$(aws lambda create-function-url-config --function-name "$LAMBDA_NAME" --auth-type NONE --query FunctionUrl --output text)"
fi
aws lambda add-permission --function-name "$LAMBDA_NAME" --statement-id PublicUrlInvoke \
  --action lambda:InvokeFunctionUrl --principal "*" --function-url-auth-type NONE >/dev/null 2>&1 || true
aws lambda add-permission --function-name "$LAMBDA_NAME" --statement-id PublicFnInvokeViaUrl \
  --action lambda:InvokeFunction --principal "*" --invoked-via-function-url >/dev/null 2>&1 || true
LAMBDA_DOMAIN="$(echo "$FUNC_URL" | sed -E 's#https://([^/]+)/?#\1#')"
echo "Lambda URL: $FUNC_URL"

# 4. Upload static UI, Excalidraw assets, and benchmark JSON to Private S3 Bucket
aws s3 cp "$REPO_ROOT/ui/index.html" "s3://${BUCKET_NAME}/index.html" \
  --content-type "text/html; charset=utf-8" --cache-control "no-cache"
aws s3 cp "$REPO_ROOT/ui/styles.css" "s3://${BUCKET_NAME}/styles.css" \
  --content-type "text/css; charset=utf-8" --cache-control "no-cache"
aws s3 cp "$REPO_ROOT/ui/app.js" "s3://${BUCKET_NAME}/app.js" \
  --content-type "application/javascript; charset=utf-8" --cache-control "no-cache"
aws s3 cp "$REPO_ROOT/ui/architecture.svg" "s3://${BUCKET_NAME}/architecture.svg" \
  --content-type "image/svg+xml" --cache-control "public, max-age=3600"
aws s3 cp "$REPO_ROOT/ui/architecture.excalidraw" "s3://${BUCKET_NAME}/architecture.excalidraw" \
  --content-type "application/json" --cache-control "public, max-age=3600"
aws s3 cp "$REPO_ROOT/ui/data/results.json" "s3://${BUCKET_NAME}/data/results.json" \
  --content-type "application/json" --cache-control "no-cache"

# 5. CloudFront OAC + Distribution
OAC_ID="$(aws cloudfront list-origin-access-controls --query "OriginAccessControlList.Items[?Name=='${OAC_NAME}'].Id | [0]" --output text)"
if [ -z "$OAC_ID" ] || [ "$OAC_ID" = "None" ]; then
  OAC_ID="$(aws cloudfront create-origin-access-control --origin-access-control-config "{
    \"Name\":\"${OAC_NAME}\",
    \"Description\":\"OAC for Enterprise Search RAG Bench S3 origin\",
    \"SigningProtocol\":\"sigv4\",
    \"SigningBehavior\":\"always\",
    \"OriginAccessControlOriginType\":\"s3\"
  }" --query OriginAccessControl.Id --output text)"
fi

DIST_ID="$(aws cloudfront list-distributions --query "DistributionList.Items[?Comment=='${DIST_COMMENT}'].Id | [0]" --output text)"
if [ -z "$DIST_ID" ] || [ "$DIST_ID" = "None" ]; then
  CALLER_REF="erag-search-$(date +%s)"
  DIST_CFG=$(cat <<EOF
{
  "CallerReference": "${CALLER_REF}",
  "Comment": "${DIST_COMMENT}",
  "Enabled": true,
  "DefaultRootObject": "index.html",
  "PriceClass": "PriceClass_100",
  "Origins": {
    "Quantity": 2,
    "Items": [
      {
        "Id": "S3WebOrigin",
        "DomainName": "${BUCKET_NAME}.s3.${AWS_REGION}.amazonaws.com",
        "OriginAccessControlId": "${OAC_ID}",
        "S3OriginConfig": { "OriginAccessIdentity": "" }
      },
      {
        "Id": "LambdaApiOrigin",
        "DomainName": "${LAMBDA_DOMAIN}",
        "CustomOriginConfig": {
          "HTTPPort": 80,
          "HTTPSPort": 443,
          "OriginProtocolPolicy": "https-only",
          "OriginSslProtocols": { "Quantity": 1, "Items": ["TLSv1.2"] }
        }
      }
    ]
  },
  "DefaultCacheBehavior": {
    "TargetOriginId": "S3WebOrigin",
    "ViewerProtocolPolicy": "redirect-to-https",
    "AllowedMethods": { "Quantity": 2, "Items": ["GET", "HEAD"] },
    "Compress": true,
    "CachePolicyId": "658327ea-f89d-4fab-a63d-7e88639e58f6"
  },
  "CacheBehaviors": {
    "Quantity": 1,
    "Items": [
      {
        "PathPattern": "/api/*",
        "TargetOriginId": "LambdaApiOrigin",
        "ViewerProtocolPolicy": "redirect-to-https",
        "AllowedMethods": {
          "Quantity": 7,
          "Items": ["GET", "HEAD", "OPTIONS", "PUT", "POST", "PATCH", "DELETE"],
          "CachedMethods": { "Quantity": 2, "Items": ["GET", "HEAD"] }
        },
        "Compress": true,
        "CachePolicyId": "4135ea2d-6df8-44a3-9df3-4b5a84be39ad",
        "OriginRequestPolicyId": "b689b0a8-53d0-40ab-baf2-68738e2966ac"
      }
    ]
  }
}
EOF
)
  DIST_ID="$(aws cloudfront create-distribution --distribution-config "$DIST_CFG" --query Distribution.Id --output text)"
fi

DIST_DOMAIN="$(aws cloudfront get-distribution --id "$DIST_ID" --query Distribution.DomainName --output text)"
DIST_ARN="arn:aws:cloudfront::${ACCOUNT_ID}:distribution/${DIST_ID}"

aws s3api put-bucket-policy --bucket "$BUCKET_NAME" --policy "{
  \"Version\":\"2012-10-17\",
  \"Statement\":[{
    \"Sid\":\"AllowCloudFrontOAC\",
    \"Effect\":\"Allow\",
    \"Principal\":{\"Service\":\"cloudfront.amazonaws.com\"},
    \"Action\":\"s3:GetObject\",
    \"Resource\":\"arn:aws:s3:::${BUCKET_NAME}/*\",
    \"Condition\":{\"StringEquals\":{\"AWS:SourceArn\":\"${DIST_ARN}\"}}
  }]
}"

aws cloudfront create-invalidation --distribution-id "$DIST_ID" --paths "/*" >/dev/null
rm -rf "$PKG_DIR" "$TMP_ZIP"

echo "=========================================="
echo "LIVE URL:        https://${DIST_DOMAIN}/"
echo "DISTRIBUTION ID: ${DIST_ID}"
echo "S3 BUCKET:       ${BUCKET_NAME}"
echo "LAMBDA NAME:     ${LAMBDA_NAME}"
echo "LAMBDA URL:      ${FUNC_URL}"
echo "LAYER ATTACHED:  ${RATE_LIMIT_LAYER}"
echo "=========================================="
