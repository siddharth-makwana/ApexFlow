// @ts-nocheck
import faker from "faker";
import TeamMember from "./models/TeamMember";
import Investment from "./models/Investment";
import Sector from "./models/Sector";
import Consultation from "./models/Consultation";

export const seedData = async () => {
  // Clear any existing database entries to ensure a clean transition to ApexFlow
  await TeamMember.deleteMany({});
  await Investment.deleteMany({});
  await Sector.deleteMany({});
  await Consultation.deleteMany({});
  console.log("Cleared old database entries");

  // 1. Seed ApexFlow TeamMembers
  const apexFlowTeam = [
    {
      name: "Siddharth Makwana",
      role: "CEO & Founder",
      bio: "Founder and CEO of ApexFlow Technologies. Passionate about automating remote workflows and building highly productive distributed teams.",
      personal_quote: "Complexity is the enemy of execution; simple automation solves everything.",
      related_insights: [
        {
          title: "The Future of Asynchronous Team Collaboration",
          date: "2026-05-12",
          link: "https://apexflow.io/blog/future-async"
        },
        {
          title: "ApexFlow Funding Round Series A Announcement",
          date: "2026-01-20",
          link: "https://apexflow.io/blog/series-a"
        }
      ]
    },
    {
      name: "Sarah Jenkins",
      role: "VP of Engineering",
      bio: "VP of Engineering at ApexFlow. Former tech lead at Slack. Specializes in building highly scalable, fault-tolerant event-driven backend systems.",
      personal_quote: "Code quality and automation go hand-in-hand.",
      related_insights: [
        {
          title: "Scaling a Redis-backed Task Queue for Workflow Automation",
          date: "2026-04-05",
          link: "https://apexflow.io/blog/scaling-redis-queue"
        },
        {
          title: "Migrating database layers from Postgres to Distributed Mongo",
          date: "2025-11-18",
          link: "https://apexflow.io/blog/postgres-to-mongo"
        }
      ]
    },
    {
      name: "Marcus Vance",
      role: "Customer Success Lead",
      bio: "Customer Success Lead at ApexFlow. Over 8 years of support leadership experience. Dedicated to providing world-class developer and customer onboarding.",
      personal_quote: "Every support ticket is an opportunity to improve our product.",
      related_insights: [
        {
          title: "How We Achieved a 98% CSAT Score for Developer Products",
          date: "2026-06-01",
          link: "https://apexflow.io/blog/achieving-high-csat"
        },
        {
          title: "A Guide to Support Tiering for SaaS Companies",
          date: "2025-09-14",
          link: "https://apexflow.io/blog/support-tiering"
        }
      ]
    },
    {
      name: "Elena Rostova",
      role: "Lead Product Manager",
      bio: "Lead Product Manager at ApexFlow. Focuses on user-centric workflow builders, drag-and-drop interfaces, and seamless third-party integrations.",
      personal_quote: "Users shouldn't have to write code to automate their jobs.",
      related_insights: [
        {
          title: "Designing the ApexFlow 2.0 Drag-and-Drop Visual Builder",
          date: "2026-02-10",
          link: "https://apexflow.io/blog/visual-builder-design"
        },
        {
          title: "Why Pre-built Connectors Beat Custom API Scripts Every Time",
          date: "2025-12-05",
          link: "https://apexflow.io/blog/prebuilt-connectors-vs-scripts"
        }
      ]
    }
  ];

  await TeamMember.insertMany(apexFlowTeam);
  console.log("Seeded ApexFlow TeamMembers");

  // 2. Seed Client Accounts (represented using the Mongoose Investment schema)
  const clientProfiles = [
    "LinearHub", "DesignFlow", "EduStream", "FinSecure", "HealthGrid", 
    "EcomForge", "CloudPulse", "DataVibe", "TalentFlow", "ScaleOps"
  ];
  const locations = [
    "San Francisco, CA", "New York, NY", "Austin, TX", "Seattle, WA", "Boston, MA",
    "Denver, CO", "Chicago, IL", "London, UK", "Berlin, DE", "Toronto, ON"
  ];
  const integrationSectors = [
    "Developer Tools", "Project Management", "Messaging & Collaboration", "CRM & Sales", "HR & Productivity"
  ];

  const clients = Array.from({ length: 100 }).map((_, index) => {
    const company_name = index < clientProfiles.length ? clientProfiles[index] : faker.company.companyName();
    const location = locations[index % locations.length];
    return {
      company_name,
      location,
      website: `https://${company_name.toLowerCase().replace(/[^a-z0-9]/g, "")}.com`,
      sectors: [
        integrationSectors[index % integrationSectors.length],
        integrationSectors[(index + 1) % integrationSectors.length]
      ],
      insights: Array.from({ length: 3 }).map((_, i) => ({
        date: faker.date.recent().toLocaleDateString(),
        title: `ApexFlow Integration setup completed for ${company_name} - Phase ${i + 1}`,
        url: `https://apexflow.io/clients/case-${company_name.toLowerCase().replace(/[^a-z0-9]/g, "")}-${i + 1}`
      }))
    };
  });

  await Investment.insertMany(clients);
  console.log("Seeded 100 Client Accounts (Investments)");

  // 3. Seed Integration Sectors (represented using the Mongoose Sector schema)
  const sectorData = [
    {
      sector: "Developer Tools",
      description: "Automations related to Git, code reviews, container pipelines, and monitoring tools.",
      companies: ["GitHub", "GitLab", "Datadog", "Docker"],
      investment_team: ["Sarah Jenkins", "Siddharth Makwana"]
    },
    {
      sector: "Project Management",
      description: "Automations related to ticket creation, sprint tracking, roadmap updates, and document sharing.",
      companies: ["Jira", "Asana", "Trello", "Monday.com"],
      investment_team: ["Elena Rostova", "Sarah Jenkins"]
    },
    {
      sector: "Messaging & Collaboration",
      description: "Automations related to real-time chat, notifications, channel announcements, and emails.",
      companies: ["Slack", "Microsoft Teams", "Discord", "Gmail"],
      investment_team: ["Sarah Jenkins", "Marcus Vance"]
    },
    {
      sector: "CRM & Sales",
      description: "Automations related to lead synchronization, contract updates, billing events, and client records.",
      companies: ["Salesforce", "HubSpot", "Stripe", "Pipedrive"],
      investment_team: ["Siddharth Makwana", "Marcus Vance"]
    },
    {
      sector: "HR & Productivity",
      description: "Automations related to onboarding pipelines, PTO logs, timesheet entry, and document signing.",
      companies: ["BambooHR", "Gusto", "Notion", "DocuSign"],
      investment_team: ["Elena Rostova", "Marcus Vance"]
    }
  ];

  await Sector.insertMany(sectorData);
  console.log("Seeded 5 Integration Sectors");

  // 4. Seed Support & Consultation Sessions (represented using the Mongoose Consultation schema)
  const consultationScenarios = [
    "Onboarding kick-off call and visual builder walk-through.",
    "Troubleshooting Slack OAuth connection issues and custom payload routing.",
    "API integration custom webhook setup for target client app.",
    "Diagnosing and resolving cyclic trigger loop error (Error 3004).",
    "Optimizing workflow execution logs for high-frequency runs.",
    "Designing custom Webhook trigger templates with conditional branching."
  ];

  const consultations = Array.from({ length: 150 }).map(() => {
    const company = faker.random.arrayElement(clientProfiles);
    return {
      date: faker.date.recent().toLocaleDateString(),
      company_name: company,
      consultation_details: faker.random.arrayElement(consultationScenarios) + " " + faker.lorem.sentence(),
      hours: faker.datatype.number({ min: 1, max: 6 })
    };
  });

  await Consultation.insertMany(consultations);
  console.log("Seeded 150 Support & Consultation Sessions");
};
