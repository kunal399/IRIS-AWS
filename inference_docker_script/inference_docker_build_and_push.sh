#!/usr/bin/env sh

export BUILDAH_FORMAT=docker
echo "Started docker build and push"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=$(aws configure get region --output text 2>/dev/null || true)
REGION="${REGION:-$AWS_REGION}"

if [ -z "$REGION" ]; then
  echo "ERROR: AWS region not configured. Set AWS_REGION or configure aws cli default region."
  exit 1
fi

echo "Current account being deployed is:" ${ACCOUNT}

IMAGE_NAME="${INF_IMAGE_NAME}"
imageTag=$(aws ecr describe-images --repository-name ${IMAGE_NAME} --output text --query 'sort_by(imageDetails,& imagePushedAt)[-1].imageTags[*]' 2>/dev/null || true)
echo "Latest image tag in the ECR repo is:" ${imageTag}

# remove spaces and replace with comma ex: "4,test2-6789,latest" or "latest,tes2-6789,4"
StrFix="$( echo "${imageTag}" | sed 's/[[:space:]]/,/g')"
echo "${StrFix}"

# getting length of the tags to see how many tags the image have
get_length_of_image_tags=$(echo "${StrFix}" |awk -F',' '{print NF}')
echo "${get_length_of_image_tags}"

# if image tag has only 1 tag and if its latest making the version as 1
# else increment the tag version to next one
if [ "${get_length_of_image_tags}" = 1 ] && [ "${StrFix}" = "latest" ]
then
  echo "Image has single tag and its latest version"
  VERSION=1
  echo "The version for current image is:" ${VERSION}
else
  # Loop through each tag
  tag_version=""
  for i in $(echo "${StrFix}" | tr ',' ' '); do
    echo "${i}"
    if echo $i | egrep -q '^v?[0-9]+$'; then
      tag_version=$(echo "${i}" | sed 's/^v//')
    fi
  done
  echo "${tag_version}"
  echo "latest incremental tag version in ECR: ${tag_version}"
  VERSION=$((tag_version + 1))
  echo "next incremental version: ${VERSION}"
fi

commitId=$1
if [ -n "$commitId" ]; then
    echo "commitId:" "${commitId}"
else
    echo "Should pass commitId as argument and cannot contain / "
    exit 1
fi

commitId="${commitId}"
LATEST="latest"
LOCAL_IMAGE_URI="${IMAGE_NAME}:v${VERSION}"
LOCAL_IMAGE_COMMIT_ID_URI="${IMAGE_NAME}:${commitId}"
LOCAL_IMAGE_URI_LATEST="${IMAGE_NAME}:${LATEST}"

ECR_IMAGE_URI="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${IMAGE_NAME}:v${VERSION}"
ECR_IMAGE_COMMIT_ID_URI="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${IMAGE_NAME}:${commitId}"
ECR_IMAGE_URI_LATEST="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${IMAGE_NAME}:${LATEST}"

echo "Local Image name is:" ${LOCAL_IMAGE_URI}
echo "Local Image commitId is:" ${LOCAL_IMAGE_COMMIT_ID_URI}
echo "Local Image latest is:" ${LOCAL_IMAGE_URI_LATEST}
echo "ECR URI is:" ${ECR_IMAGE_URI}
echo "ECR commitId URI is:" ${ECR_IMAGE_COMMIT_ID_URI}
echo "ECR URI latest is:" ${ECR_IMAGE_URI_LATEST}

WIZ_SECRET_ARN="${WIZ_SECRET_ARN:-}"
WIZ_SECRET_JSON=""
if [ -n "$WIZ_SECRET_ARN" ]; then
  WIZ_SECRET_JSON="$(aws secretsmanager get-secret-value --secret-id ${WIZ_SECRET_ARN} --query SecretString --output text 2>/dev/null || true)"
fi
WIZ_CLIENT_ID=$(echo $WIZ_SECRET_JSON | sed -En 's/.*"CLIENT_ID":"([^"]*).*/\1/p')
WIZ_CLIENT_SECRET=$(echo $WIZ_SECRET_JSON | sed -En 's/.*"CLIENT_SECRET":"([^"]*).*/\1/p')

echo "Local Image Build Started for Inference"
IMAGE_ID=$(podman build -q \
  -t "${LOCAL_IMAGE_COMMIT_ID_URI}" \
  -t "${LOCAL_IMAGE_URI}" \
  -t "${LOCAL_IMAGE_URI_LATEST}" \
  -f inference_docker_script/Dockerfile .)
podman save "$IMAGE_ID" -o inference_scan.tar

if [ -n "$WIZ_CLIENT_ID" ] && [ -n "$WIZ_CLIENT_SECRET" ]; then
  echo "Starting wiz scan"
  curl -o wizcli https://wizcli.app.wiz.io/latest/wizcli-linux-amd64 && chmod +x wizcli
  ./wizcli auth --id "$WIZ_CLIENT_ID" --secret "$WIZ_CLIENT_SECRET"
  ./wizcli docker scan --image inference_scan.tar
else
  echo "Skipping Wiz scan (no WIZ_SECRET_ARN / credentials in this account)"
fi

echo "Tag Images for ECR & Nexus"
podman tag ${LOCAL_IMAGE_URI} ${ECR_IMAGE_URI}
podman tag ${LOCAL_IMAGE_COMMIT_ID_URI} ${ECR_IMAGE_COMMIT_ID_URI}
podman tag ${LOCAL_IMAGE_URI_LATEST} ${ECR_IMAGE_URI_LATEST}
rm inference_scan.tar

aws ecr describe-repositories --repository-names "${IMAGE_NAME}" > /dev/null 2>&1

if [ $? -ne 0 ]
then
    aws ecr create-repository --repository-name "${IMAGE_NAME}" > /dev/null
fi

aws ecr get-login-password --region "${REGION}" | podman login --username AWS --password-stdin "${ACCOUNT}".dkr.ecr."${REGION}".amazonaws.com
echo "Logged in to ECR"

echo "Push image to ECR"
podman push ${ECR_IMAGE_COMMIT_ID_URI}
podman push ${ECR_IMAGE_URI}
podman push ${ECR_IMAGE_URI_LATEST}
echo "Inference Image pushed to ECR successfully completed"
